import infini.ops
import pytest
import torch

from tests.blas_reduction import check_reduction
from tests.blas_utils import VECTOR_CASES, Vector


if not hasattr(infini.ops, "BlasDot"):
    pytest.skip("BlasDot is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", VECTOR_CASES)
def test_blas_dot(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device)
    y = Vector(n, incy, device)
    expected = torch.dot(x.initial.double(), y.initial.double()).item()
    check_reduction(
        infini.ops.blas_dot, (x.tensor, y.tensor), expected, implementation_index
    )
    x.check(x.initial, exact=True)
    y.check(y.initial, exact=True)


def test_blas_dot_cancellation(device, implementation_index):
    x = torch.tensor([1e8, 1.0, -1e8], device=device, dtype=torch.float32)
    check_reduction(
        infini.ops.blas_dot, (x, torch.ones_like(x)), 1.0, implementation_index
    )


def test_blas_dot_shared_inputs(device, implementation_index):
    x = Vector(1025, 3, device)
    expected = x.initial.double().square().sum().item()
    check_reduction(
        infini.ops.blas_dot, (x.tensor, x.tensor), expected, implementation_index
    )
    x.check(x.initial, exact=True)
