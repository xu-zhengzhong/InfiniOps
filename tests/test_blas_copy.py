import infini.ops
import pytest
import torch

from tests.blas_utils import UPDATE_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasCopy"):
    pytest.skip("`BlasCopy` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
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


@pytest.mark.parametrize("negative_output", [False, True])
def test_blas_copy_rejects_negative_views(
    negative_output, device, implementation_index
):
    # Conjugation leaves the storage and strides of `imag` unchanged.
    x = torch.tensor([1j, 2j], dtype=torch.complex64).to(device)
    y = torch.tensor([3j, 4j], dtype=torch.complex64).to(device)
    copy = infini.ops.BlasCopy(x.imag, y.imag)
    src = x.imag if negative_output else x.conj().imag
    dst = y.conj().imag if negative_output else y.imag
    assert src.is_neg() or dst.is_neg()

    with pytest.raises(ValueError, match="is_neg"):
        infini.ops.blas_copy(
            src,
            dst,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    with pytest.raises(ValueError, match="is_neg"):
        infini.ops.BlasCopy(src, dst)

    with pytest.raises(ValueError, match="is_neg"):
        copy(src, dst)

    assert torch.equal(x.imag.cpu(), torch.tensor([1.0, 2.0]))
    assert torch.equal(y.imag.cpu(), torch.tensor([3.0, 4.0]))
