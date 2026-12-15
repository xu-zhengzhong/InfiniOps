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


if not hasattr(infini.ops, "BlasIamin"):
    pytest.skip("`BlasIamin` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", UNARY_CASES)
def test_blas_iamin(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    expected = x.initial.abs().argmin().item() + 1 if n else 0
    check_reduction(infini.ops.blas_iamin, (x.tensor,), expected, implementation_index)
    x.check(x.initial, exact=True)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([3.0, -0.0, 0.0], 2),
        ([-(2.0**-149), 0.0], 2),
        ([inf, -inf, -1.0], 3),
        ([-0.0, nan, nan], 2),
    ],
)
def test_blas_iamin_special(values, expected, device, implementation_index):
    x = torch.tensor(values, dtype=torch.float32).to(device)

    if any(isnan(v) for v in values) and is_metax(device, infini.ops.BlasIamin):
        expected = mcblas_reduction("mcblasIsamin", x)

    check_reduction(infini.ops.blas_iamin, (x,), expected, implementation_index)


@pytest.mark.parametrize("pair", [[1.0, -1.0], [nan, nan]])
def test_blas_iamin_cross_tile_tie(pair, device, implementation_index):
    x = torch.full((4097,), 5.0, dtype=torch.float32)
    x[1023:1025] = torch.tensor(pair)
    x = x.to(device)
    expected = 1024

    if isnan(pair[0]) and is_metax(device, infini.ops.BlasIamin):
        expected = mcblas_reduction("mcblasIsamin", x)

    check_reduction(infini.ops.blas_iamin, (x,), expected, implementation_index)
