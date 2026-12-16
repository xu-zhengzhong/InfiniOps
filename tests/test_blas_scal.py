import infini.ops as ops
import pytest
import torch

from tests import blas_utils as blas
from tests.utils import get_stream


@pytest.mark.parametrize("n, incx", ((0, 1), (1, 3), (4, 1), (4, 2)))
@pytest.mark.parametrize("value", (-2.0, 0.0, 0.1))
def test_blas_scal(n, incx, value, device, implementation_index):
    storage, x, before = blas.guarded(blas.X[:n], incx, device)
    scalar = torch.tensor(value)
    alpha = scalar.to(device)
    expected = scalar.double() * blas.X[:n].double()
    ops.blas_scal(
        alpha, x, stream=get_stream(device), implementation_index=implementation_index
    )
    blas.assert_arithmetic(storage, before, incx, expected)
    blas.assert_bits(alpha, scalar)


def test_blas_scal_dispatch(device, implementation_index):
    alpha, x = blas.check_dispatch(
        ops.blas_scal,
        ops.BlasScal,
        device,
        implementation_index,
        (blas.ALPHA, blas.X),
        (blas.ALPHA, blas.ALPHA * blas.X),
    )
    alpha.fill_(0.5)
    ops.blas_scal(alpha, x)
    blas.assert_bits(x, -blas.X)


def test_blas_scal_invalid(device, implementation_index):
    blas.check_invalid(ops.blas_scal, device, implementation_index, blas.ALPHA, blas.X)
    x = blas.X.to(device)
    blas.check_overlap(ops.blas_scal, implementation_index, x[0], x)
    blas.check_overlap(ops.blas_scal, implementation_index, x[1], x[::2])
