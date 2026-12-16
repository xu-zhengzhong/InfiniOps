import infini.ops as ops
import pytest
import torch

from tests import blas_utils as blas
from tests.utils import get_stream


@pytest.mark.parametrize("n, incx, incy", ((0, 1, 1), (1, 2, 3), (4, 1, 1), (4, 2, 3)))
@pytest.mark.parametrize("value", (-2.0, 0.0, 0.1))
def test_blas_axpy(n, incx, incy, value, device, implementation_index):
    src, x, before_x = blas.guarded(blas.X[:n], incx, device)
    dst, y, before_y = blas.guarded(blas.Y[:n], incy, device)
    scalar = torch.tensor(value)
    alpha = scalar.to(device)
    expected = scalar.double() * blas.X[:n].double() + blas.Y[:n].double()
    ops.blas_axpy(
        alpha,
        x,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    blas.assert_arithmetic(dst, before_y, incy, expected)
    blas.assert_bits(src, before_x)
    blas.assert_bits(alpha, scalar)


def test_blas_axpy_zero_alpha(device, implementation_index):
    values = torch.tensor([float("nan"), float("inf")])
    x = values.to(device)
    y = torch.tensor([1.0, -2.0], device=device)
    alpha = torch.tensor(0.0, device=device)
    ops.blas_axpy(
        alpha,
        x,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    blas.assert_bits(y, torch.tensor([1.0, -2.0]))
    blas.assert_bits(x, values)


def test_blas_axpy_read_only_alias(device, implementation_index):
    x = blas.X.to(device)
    y = blas.Y.to(device)
    ops.blas_axpy(
        x[0], x, y, stream=get_stream(device), implementation_index=implementation_index
    )
    blas.assert_bits(x, blas.X)
    blas.assert_bits(y, blas.X[0] * blas.X + blas.Y)


def test_blas_axpy_dispatch(device, implementation_index):
    alpha, x, y = blas.check_dispatch(
        ops.blas_axpy,
        ops.BlasAxpy,
        device,
        implementation_index,
        (blas.ALPHA, blas.X, blas.Y),
        (blas.ALPHA, blas.X, blas.ALPHA * blas.X + blas.Y),
    )
    alpha.fill_(2.0)
    ops.blas_axpy(alpha, x, y)
    blas.assert_bits(y, blas.Y)


def test_blas_axpy_invalid(device, implementation_index):
    blas.check_invalid(
        ops.blas_axpy, device, implementation_index, blas.ALPHA, blas.X, blas.Y
    )
    blas.check_vector_overlap(
        ops.blas_axpy, device, implementation_index, blas.ALPHA.to(device)
    )
    x, y = blas.X.to(device), blas.Y.to(device)
    blas.check_overlap(ops.blas_axpy, implementation_index, y[1], x, y)
