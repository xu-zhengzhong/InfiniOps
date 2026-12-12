import infini.ops
import pytest
import torch

from tests.blas_utils import VECTOR_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasCopy"):
    pytest.skip("BlasCopy is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", VECTOR_CASES)
def test_blas_copy(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device, special_bits=True)
    y = Vector(n, incy, device)
    infini.ops.blas_copy(
        x.tensor,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x.check(x.initial, exact=True)
    y.check(x.initial, exact=True)


def test_blas_copy_rejects_broadcast_and_overlap(device, implementation_index):
    storage = torch.arange(9, device=device, dtype=torch.float32)
    before = storage.cpu().clone()
    for x in (storage[:1], storage[:-1]):
        with pytest.raises(ValueError):
            infini.ops.blas_copy(
                x,
                storage[1:],
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
    assert torch.equal(storage.cpu(), before)
