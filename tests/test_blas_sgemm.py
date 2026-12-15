import infini.ops
import pytest
import torch

from tests.blas_utils import check_wrong_device
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasSgemm"):
    pytest.skip("`BlasSgemm` is unavailable in this build", allow_module_level=True)


def _matrix(rows, cols, order, pad, poison, device):
    height, width = (rows, cols) if order == "R" else (cols, rows)
    initial = torch.full((height, width + pad), -12345.0)
    values = initial[:, :width]

    if poison:
        values.fill_(float("nan"))
    else:
        values.uniform_(-1, 1)

    storage = initial.to(device)
    matrix = storage[:, :width]

    return (matrix if order == "R" else matrix.T), storage, initial


@pytest.mark.parametrize(
    "m, n, k, alpha, beta",
    (
        (0, 5, 3, 1.0, 0.0),
        (7, 0, 3, 1.0, 0.5),
        (3, 5, 0, float("nan"), 0.0),
        (5, 7, 0, 1.0, -1.0),
        (4, 4, 4, 0.0, 1.0),
        (3, 7, 9, 0.0, 0.0),
        (5, 8, 7, 0.0, 0.5),
        (1, 1, 1, 0.5, 1.0),
        (1, 63, 31, 1.0, -1.0),
        (9, 1, 33, 1.0, 0.0),
        (4, 64, 32, -1.0, 0.5),
        (9, 65, 67, 0.5, 1.0),
        (41, 193, 97, -1.0, 0.5),
    ),
)
@pytest.mark.parametrize(
    "trans_a, trans_b, orders, pad",
    (
        (False, False, "RRR", 0),
        (False, True, "RCC", 2),
        (True, False, "CRC", 3),
        (True, True, "RRR", 1),
        (False, False, "CCC", 5),
    ),
)
def test_blas_sgemm(
    m, n, k, alpha, beta, trans_a, trans_b, orders, pad, device, implementation_index
):
    a, a_store, a_before = _matrix(
        *((k, m) if trans_a else (m, k)), orders[0], pad, alpha == 0, device
    )
    b, b_store, b_before = _matrix(
        *((n, k) if trans_b else (k, n)), orders[1], pad, alpha == 0, device
    )
    c, c_store, c_before = _matrix(m, n, orders[2], pad, beta == 0, device)
    expected = (
        beta * c.cpu().double() if beta else torch.zeros(m, n, dtype=torch.double)
    )

    if k and alpha:
        left = (a.T if trans_a else a).cpu().double()
        right = (b.T if trans_b else b).cpu().double()
        expected += alpha * (left @ right)

    result = infini.ops.blas_sgemm(
        a,
        b,
        trans_a,
        trans_b,
        alpha,
        beta,
        c,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert result is None
    torch.testing.assert_close(c.cpu().double(), expected, rtol=1e-4, atol=1e-4)

    if pad:
        assert torch.equal(c_store.cpu()[:, -pad:], c_before[:, -pad:])

    for storage, initial in ((a_store, a_before), (b_store, b_before)):
        torch.testing.assert_close(
            storage.cpu(), initial, rtol=0, atol=0, equal_nan=True
        )


def test_blas_sgemm_fp32_cancellation(device):
    # Both terms would round to the same value with a ten-bit mantissa.
    a = torch.tensor([[1.000244140625, -1.0]], device=device)
    b = torch.full((2, 1), 4096.0, device=device)
    c = torch.empty((1, 1), device=device)
    infini.ops.blas_sgemm(a, b, False, False, 1.0, 0.0, c, stream=get_stream(device))
    assert c.item() == 1.0


def test_blas_sgemm_checks_device_on_noop(device, implementation_index):
    a = torch.ones((2, 3), device=device)
    b = torch.ones((3, 4), device=device)
    c = torch.full((2, 4), 7.0, device=device)
    check_wrong_device(
        infini.ops.BlasSgemm,
        infini.ops.blas_sgemm,
        (a, b, False, False, 0.0, 1.0, c),
        implementation_index,
    )


def test_blas_sgemm_shared_inputs_and_overlap(device, implementation_index):
    a = torch.arange(9, dtype=torch.float32, device=device).view(3, 3)
    c = torch.zeros_like(a)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    before = a.cpu().clone()
    infini.ops.blas_sgemm(a, a, False, False, 1.0, 0.0, c, **kwargs)
    expected = before @ before
    assert torch.equal(c.cpu(), expected)

    # Reuse the same cached geometry with different storage relationships.
    for left, right, dst in ((a, c, a), (a, c, c), (a, a, a)):
        with pytest.raises(ValueError):
            infini.ops.blas_sgemm(left, right, False, False, 1.0, 0.0, dst, **kwargs)

    assert torch.equal(a.cpu(), before)
    assert torch.equal(c.cpu(), expected)


def test_blas_sgemm_rejects_invalid_views(device, implementation_index):
    a = torch.ones((2, 3), device=device)
    b = torch.ones((3, 4), device=device)
    c = torch.zeros((2, 4), device=device)

    for left, right, dst in (
        (a[0], b, c),
        (a.half(), b, c),
        (a, b[:2], c),
        (a.T, b, c),
        (a, b.T, c),
        (a, b, c.T),
        (a.as_strided((2, 3), (2, 1)), b, c),
        (a, b, c.as_strided((2, 4), (1, 1))),
    ):
        with pytest.raises(ValueError):
            infini.ops.blas_sgemm(
                left,
                right,
                False,
                False,
                1.0,
                0.0,
                dst,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )

    assert torch.equal(c.cpu(), torch.zeros(2, 4))
