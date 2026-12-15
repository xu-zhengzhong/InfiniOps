from math import inf, isnan, nan

import infini.ops
import pytest
import torch

from tests.blas_utils import (
    UNARY_CASES,
    Vector,
    check_reduction,
    is_metax,
    mcblas_reduction,
)
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasIamax"):
    pytest.skip("`BlasIamax` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", UNARY_CASES)
def test_blas_iamax(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    expected = x.initial.abs().argmax().item() + 1 if n else 0
    check_reduction(infini.ops.blas_iamax, (x.tensor,), expected, implementation_index)
    x.check(x.initial, exact=True)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([-0.0, 0.0], 1),
        ([0.0, -(2.0**-149), 0.0], 2),
        ([3.0, -inf, inf], 2),
        ([inf, nan, nan], 2),
    ],
)
def test_blas_iamax_special(values, expected, device, implementation_index):
    x = torch.tensor(values, dtype=torch.float32).to(device)

    if any(isnan(v) for v in values) and is_metax(device, infini.ops.BlasIamax):
        expected = mcblas_reduction("mcblasIsamax", x)

    check_reduction(infini.ops.blas_iamax, (x,), expected, implementation_index)


@pytest.mark.parametrize("pair", [[-5.0, 5.0], [nan, nan]])
def test_blas_iamax_cross_tile_tie(pair, device, implementation_index):
    x = torch.zeros(4097, dtype=torch.float32)
    x[1023:1025] = torch.tensor(pair)
    x = x.to(device)
    expected = 1024

    if isnan(pair[0]) and is_metax(device, infini.ops.BlasIamax):
        expected = mcblas_reduction("mcblasIsamax", x)

    check_reduction(infini.ops.blas_iamax, (x,), expected, implementation_index)


def test_blas_iamax_requires_int32_scalar(device, implementation_index):
    x = torch.ones(3, device=device)

    for out in (x.new_empty(()), torch.empty(1, dtype=torch.int32, device=device)):
        with pytest.raises(ValueError):
            infini.ops.blas_iamax(
                x,
                out,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
