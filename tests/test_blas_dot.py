import infini.ops
import pytest
import torch

from tests.blas_utils import (
    VECTOR_CASES,
    Vector,
    check_reduction,
    is_metax,
    mcblas_reduction,
)
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasDot"):
    pytest.skip("`BlasDot` is unavailable in this build", allow_module_level=True)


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


def _check_extreme_dot(x, expected, device, implementation_index, *, rounded):
    x = x.to(device)
    y = torch.ones_like(x)

    if is_metax(device, infini.ops.BlasDot):
        # Only the documented FP32 reduction order may change the exact sum.
        reference = mcblas_reduction("mcblasSdot", x, y)
        assert reference in (expected, rounded)
        expected = reference

    check_reduction(infini.ops.blas_dot, (x, y), expected, implementation_index, atol=0)


@pytest.mark.parametrize("n", [3, 4097])
def test_blas_dot_cancellation(n, device, implementation_index):
    x = torch.zeros(n, dtype=torch.float32)
    # A later partial must contribute both its rounded sum and correction.
    x[n // 4 : n // 4 + 2] = torch.tensor([1e8, 1.0])
    x[-1] = -1e8
    _check_extreme_dot(x, 1.0, device, implementation_index, rounded=0.0)


def test_blas_dot_partial_overflow(device, implementation_index):
    limit = torch.finfo(torch.float32).max
    x = torch.zeros(1024)
    x[0] = -limit
    x[256:258] = limit
    _check_extreme_dot(x, limit, device, implementation_index, rounded=float("inf"))


def test_blas_dot_shared_inputs(device, implementation_index):
    x = Vector(1025, 3, device)
    expected = x.initial.double().square().sum().item()
    check_reduction(
        infini.ops.blas_dot, (x.tensor, x.tensor), expected, implementation_index
    )
    x.check(x.initial, exact=True)


def test_blas_dot_rechecks_output_overlap(device, implementation_index):
    x = torch.arange(8, dtype=torch.float32, device=device)
    y = torch.ones_like(x)
    out = x.new_empty(())
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.blas_dot(x, y, out, **kwargs)
    assert out.item() == 28.0

    for invalid in (x[-1], y[0], out.int(), out.reshape(1)):
        with pytest.raises(ValueError):
            infini.ops.blas_dot(x, y, invalid, **kwargs)

    assert x[-1].item() == 7 and y[0].item() == 1
