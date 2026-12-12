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


@pytest.mark.parametrize("n", [3, 4097])
def test_blas_dot_cancellation(n, device, implementation_index):
    x = torch.zeros(n, dtype=torch.float32)
    # A later partial must contribute both its rounded sum and correction.
    x[n // 4 : n // 4 + 2] = torch.tensor([1e8, 1.0])
    x[-1] = -1e8
    x = x.to(device)
    check_reduction(
        infini.ops.blas_dot, (x, torch.ones_like(x)), 1.0, implementation_index
    )


def test_blas_dot_partial_overflow(device, implementation_index):
    limit = torch.finfo(torch.float32).max
    x = torch.zeros(1024)
    x[0] = -limit
    x[256:258] = limit
    x = x.to(device)
    check_reduction(
        infini.ops.blas_dot, (x, torch.ones_like(x)), limit, implementation_index
    )


def test_blas_dot_shared_inputs(device, implementation_index):
    x = Vector(1025, 3, device)
    expected = x.initial.double().square().sum().item()
    check_reduction(
        infini.ops.blas_dot, (x.tensor, x.tensor), expected, implementation_index
    )
    x.check(x.initial, exact=True)
