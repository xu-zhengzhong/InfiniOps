from math import inf, nan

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


if not hasattr(infini.ops, "BlasNrm2"):
    pytest.skip("`BlasNrm2` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", UNARY_CASES)
def test_blas_nrm2(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    expected = torch.linalg.vector_norm(x.initial.double()).item()
    check_reduction(
        infini.ops.blas_nrm2, (x.tensor,), expected, implementation_index, atol=0
    )
    x.check(x.initial, exact=True)


def _check_extreme_norm(x, device, implementation_index):
    expected = torch.linalg.vector_norm(x.double()).item()
    unscaled = x.square().sum().sqrt().item()
    x = x.to(device)

    # Some mcBLAS versions square unscaled FP32 values. Only allow saturation
    # if those exact inputs also saturate in the independent FP32 calculation.
    if (
        0 < expected < inf
        and unscaled in (0, inf)
        and is_metax(device, infini.ops.BlasNrm2)
    ):
        reference = mcblas_reduction("mcblasSnrm2", x)
        assert reference == unscaled or reference == pytest.approx(
            expected, rel=1e-4, abs=0
        )
        expected = reference

    check_reduction(infini.ops.blas_nrm2, (x,), expected, implementation_index, atol=0)


@pytest.mark.parametrize(
    "value, tail",
    [
        (0, -0.0),
        (1e-30, -1e-30),
        (1e30, -1e30),
        (1e-30, 1e30),
        (2.0**-60, -(2.0**-60)),
        (2.0**-60, 2.0**50),
        (1, 32),
        (inf, -inf),
        (inf, nan),
        (nan, inf),
    ],
)
def test_blas_nrm2_scale_change_across_tiles(value, tail, device, implementation_index):
    # The last of four ranges spans two tiles, forcing a local scale change.
    x = torch.full((4097,), value, dtype=torch.float32)
    x[-1] = tail
    _check_extreme_norm(x, device, implementation_index)


@pytest.mark.parametrize("n", [1, 4097])
@pytest.mark.parametrize("bits", [1, 0x007FFFFF, 0x00800000, 0x7F7FFFFF])
def test_blas_nrm2_fp32_limits(n, bits, device, implementation_index):
    x = torch.zeros(n, dtype=torch.int32)
    x[-1] = bits
    _check_extreme_norm(x.view(torch.float32), device, implementation_index)
