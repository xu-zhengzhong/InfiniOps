import infini.ops as ops
import pytest

from tests import blas_utils as blas
from tests.utils import get_stream


@pytest.mark.parametrize("n, incx, incy", blas.LAYOUTS)
def test_blas_copy(n, incx, incy, device, implementation_index):
    src, x, before = blas.guarded(blas.BITS[:n], incx, device)
    dst, y, expected = blas.guarded(blas.BITS.flip(0)[:n], incy, device)
    expected[1:-1:incy] = before[1:-1:incx]
    ops.blas_copy(
        x, y, stream=get_stream(device), implementation_index=implementation_index
    )
    blas.assert_bits(src, before)
    blas.assert_bits(dst, expected)


def test_blas_copy_dispatch(device, implementation_index):
    blas.check_dispatch(
        ops.blas_copy,
        ops.BlasCopy,
        device,
        implementation_index,
        (blas.X, blas.Y),
        (blas.X, blas.X),
    )


def test_blas_copy_invalid(device, implementation_index):
    blas.check_invalid(ops.blas_copy, device, implementation_index, blas.X, blas.Y)
    blas.check_vector_overlap(ops.blas_copy, device, implementation_index)
