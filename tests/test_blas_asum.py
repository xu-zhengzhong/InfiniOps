import infini.ops
import pytest
import torch

from tests.blas_reduction import UNARY_CASES, check_reduction
from tests.blas_utils import Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasAsum"):
    pytest.skip("BlasAsum is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", UNARY_CASES)
def test_blas_asum(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    expected = x.initial.double().abs().sum().item()
    check_reduction(infini.ops.blas_asum, (x.tensor,), expected, implementation_index)
    x.check(x.initial, exact=True)


@pytest.mark.parametrize("n", [3, 4097])
@pytest.mark.parametrize("special", [float("-inf"), float("nan")])
def test_blas_asum_nonfinite(n, special, device, implementation_index):
    x = torch.full((n,), -3.0, dtype=torch.float32)
    x[-1] = special
    x = x.to(device)
    check_reduction(infini.ops.blas_asum, (x,), abs(special), implementation_index)


def test_blas_asum_rejects_invalid_out(device, implementation_index):
    x = Vector(33, 2, device)
    out = torch.empty((), device=device, dtype=torch.float32)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.blas_asum(x.tensor, out, **kwargs)
    for invalid in (out.reshape(1), out.int(), x.tensor[-1]):
        with pytest.raises(ValueError):
            infini.ops.blas_asum(x.tensor, invalid, **kwargs)
    x.check(x.initial, exact=True)
