import infini.ops
import pytest
import torch

from tests.blas_utils import UPDATE_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasSwap"):
    pytest.skip("`BlasSwap` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
def test_blas_swap(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device, special_bits=True)
    y = Vector(n, incy, device)
    infini.ops.blas_swap(
        x.tensor,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x.check(y.initial, exact=True)
    y.check(x.initial, exact=True)


def test_blas_swap_rejects_overlapping_writes(device, implementation_index):
    storage = torch.arange(33, device=device, dtype=torch.float32)
    before = storage.cpu().clone()

    with pytest.raises(ValueError):
        infini.ops.blas_swap(
            storage[:-1],
            storage[1:],
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    assert torch.equal(storage.cpu(), before)
