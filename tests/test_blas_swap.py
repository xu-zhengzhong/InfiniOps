import infini.ops as ops
import pytest

from tests import blas_utils as blas
from tests.utils import get_stream


@pytest.mark.parametrize("n, incx, incy", blas.LAYOUTS)
def test_blas_swap(n, incx, incy, device, implementation_index):
    a, x, expected_x = blas.guarded(blas.BITS[:n], incx, device)
    b, y, expected_y = blas.guarded(blas.BITS.flip(0)[:n], incy, device)
    original_x = expected_x[1:-1:incx].clone()
    expected_x[1:-1:incx] = expected_y[1:-1:incy]
    expected_y[1:-1:incy] = original_x
    ops.blas_swap(
        x, y, stream=get_stream(device), implementation_index=implementation_index
    )
    blas.assert_bits(a, expected_x)
    blas.assert_bits(b, expected_y)


def test_blas_swap_dispatch(device, implementation_index):
    blas.check_dispatch(
        ops.blas_swap,
        ops.BlasSwap,
        device,
        implementation_index,
        (blas.X, blas.Y),
        (blas.Y, blas.X),
    )


def test_blas_swap_invalid(device, implementation_index):
    blas.check_invalid(ops.blas_swap, device, implementation_index, blas.X, blas.Y)
    blas.check_vector_overlap(ops.blas_swap, device, implementation_index)
