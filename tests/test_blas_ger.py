import infini.ops
import pytest
import torch

from tests.blas_utils import Vector, check_wrong_device, is_metax, mcblas_ger
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasGer"):
    pytest.skip("`BlasGer` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize(
    "m, n, alpha",
    (
        (0, 3, 1.0),
        (7, 0, -1.0),
        (7, 9, 0.0),
        (1, 33, 0.5),
        (65, 1, -1.0),
        (3, 1023, 1.0),
        (3, 1024, -0.5),
        (17, 1025, 0.5),
        (1025, 257, -0.625),
    ),
)
@pytest.mark.parametrize(
    "column_major, pad, incx, incy",
    ((False, 0, 1, 1), (False, 3, 2, 3), (True, 0, 2, 1), (True, 5, 1, 3)),
)
def test_blas_ger(
    m, n, alpha, column_major, pad, incx, incy, device, implementation_index
):
    x = Vector(m, incx, device, special_bits=alpha == 0)
    y = Vector(n, incy, device, special_bits=alpha == 0)
    height, width = (n, m) if column_major else (m, n)
    initial = torch.rand(height, width + pad) * 2 - 1
    initial[:, width:] = -12345.0
    storage = initial.to(device)
    a = storage[:, :width]

    if column_major:
        a = a.T

    expected = a.cpu().double()

    if alpha:
        expected += alpha * torch.outer(x.initial.double(), y.initial.double())

    result = infini.ops.blas_ger(
        x.tensor,
        y.tensor,
        alpha,
        a,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert result is None
    torch.testing.assert_close(a.cpu().double(), expected, rtol=1e-5, atol=1e-5)
    assert torch.equal(storage.cpu()[:, width:], initial[:, width:])
    x.check(x.initial, exact=True)
    y.check(y.initial, exact=True)


def test_blas_ger_accepts_shared_inputs(device):
    x = Vector(17, 3, device)
    a = torch.zeros((17, 17), device=device)
    infini.ops.blas_ger(x.tensor, x.tensor, 1.0, a, stream=get_stream(device))
    expected = torch.outer(x.initial.double(), x.initial.double())
    torch.testing.assert_close(a.cpu().double(), expected, rtol=1e-5, atol=1e-5)
    x.check(x.initial, exact=True)


@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("alpha", [1e12, 1e30])
def test_blas_ger_scaling(column_major, alpha, device):
    x = torch.full((2,), 1e-20, device=device)
    y = torch.full((3,), 1e20, device=device)
    a = torch.zeros((3, 2) if column_major else (2, 3), device=device)

    if column_major:
        a = a.T

    expected = (alpha * torch.outer(x.cpu().double(), y.cpu().double())).float()

    if is_metax(device, infini.ops.BlasGer):
        reference = mcblas_ger(a, x, y, alpha).cpu()

        # MACA 3.2.1 scales `y` first for row-major output, overflowing at 1e30.
        if not column_major and alpha == 1e30 and torch.isposinf(reference).all():
            expected.fill_(float("inf"))

        torch.testing.assert_close(reference, expected)

    infini.ops.blas_ger(x, y, alpha, a, stream=get_stream(device))
    torch.testing.assert_close(a.cpu(), expected)


def test_blas_ger_checks_device_on_noop(device, implementation_index):
    x = torch.ones(2, device=device)
    a = torch.zeros((2, 2), device=device)
    check_wrong_device(
        infini.ops.BlasGer, infini.ops.blas_ger, (x, x, 0.0, a), implementation_index
    )


def test_blas_ger_rejects_invalid_output(device, implementation_index):
    x = torch.ones(2, device=device)
    y = torch.ones(3, device=device)
    a = torch.zeros((2, 3), device=device)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.blas_ger(x, y, 1.0, a, **kwargs)
    before = a.cpu().clone()

    for left, right, out in (
        (a[0, :2], y, a),
        (x, a[0], a),
        (x, y, a.T),
        (x, y, a.as_strided((2, 3), (2, 1))),
    ):
        with pytest.raises(ValueError):
            infini.ops.blas_ger(left, right, 1.0, out, **kwargs)

    assert torch.equal(a.cpu(), before)
