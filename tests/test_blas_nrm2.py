from math import inf, nan

import infini.ops
import pytest
import torch

from tests.blas_reduction import UNARY_CASES, check_reduction
from tests.blas_utils import Vector


if not hasattr(infini.ops, "BlasNrm2"):
    pytest.skip("BlasNrm2 is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", UNARY_CASES)
def test_blas_nrm2(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    expected = torch.linalg.vector_norm(x.initial.double()).item()
    check_reduction(
        infini.ops.blas_nrm2, (x.tensor,), expected, implementation_index, atol=0
    )
    x.check(x.initial, exact=True)


@pytest.mark.parametrize(
    "value, tail",
    [
        (0, -0.0),
        (1e-30, -1e-30),
        (1e30, -1e30),
        (1e-30, 1e30),
        (1, 32),
        (inf, -inf),
        (inf, nan),
        (nan, inf),
    ],
)
def test_blas_nrm2_scale_change_across_tiles(value, tail, device, implementation_index):
    x = torch.full((1025,), value, dtype=torch.float32)
    x[-1] = tail
    expected = torch.linalg.vector_norm(x.double()).item()
    check_reduction(
        infini.ops.blas_nrm2, (x.to(device),), expected, implementation_index, atol=0
    )


@pytest.mark.parametrize("bits", [1, 0x007FFFFF, 0x00800000, 0x7F7FFFFF])
def test_blas_nrm2_fp32_limits(bits, device, implementation_index):
    x = torch.tensor([bits], dtype=torch.int32).view(torch.float32)
    check_reduction(
        infini.ops.blas_nrm2, (x.to(device),), x.item(), implementation_index, atol=0
    )
