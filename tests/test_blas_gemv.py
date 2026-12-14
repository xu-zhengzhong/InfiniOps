import infini.ops
import pytest
import torch

from tests import test_cpp_api
from tests.blas_utils import Vector, is_metax, mcblas_gemv, prepare_cpp_test
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasGemv"):
    pytest.skip("BlasGemv is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize(
    "rows, cols, alpha, beta",
    (
        (0, 7, 1.0, 0.0),
        (3, 0, 1.0, 0.5),
        (1, 1, 0.5, 1.0),
        (65, 1, -1.0, 0.0),
        (7, 9, 0.0, 1.0),
        (7, 33, 0.0, -1.0),
        (11, 5, 0.0, 0.0),
        (3, 1023, 1.0, 0.5),
        (7, 1024, 0.5, 0.0),
        (9, 1025, -1.0, 1.0),
        (257, 1024, -0.625, 0.5),
    ),
)
@pytest.mark.parametrize(
    "column_major, trans, pad, incx, incy",
    (
        (False, False, 0, 1, 1),
        (False, True, 3, 2, 3),
        (True, False, 2, 3, 2),
        (True, True, 0, 1, 2),
    ),
)
def test_blas_gemv(
    rows,
    cols,
    alpha,
    beta,
    column_major,
    trans,
    pad,
    incx,
    incy,
    device,
    implementation_index,
):
    height, width = (cols, rows) if column_major else (rows, cols)
    initial = torch.rand(height, width + pad) * 2 - 1
    initial[:, width:] = -12345.0
    if alpha == 0:
        initial[:, :width] = float("nan")
    storage = initial.to(device)
    a = storage[:, :width]
    if column_major:
        a = a.T
    m, n = (cols, rows) if trans else (rows, cols)
    x = Vector(n, incx, device)
    # Poison old values when GEMV must not read them.
    y = Vector(m, incy, device, special_bits=beta == 0 and n > 0)
    expected = y.initial.double()
    if m and n:
        expected = beta * expected if beta else torch.zeros_like(expected)
        if alpha:
            op_a = a.T if trans else a
            expected += alpha * torch.mv(op_a.cpu().double(), x.initial.double())

    result = infini.ops.blas_gemv(
        a,
        x.tensor,
        alpha,
        beta,
        trans,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert result is None
    torch.testing.assert_close(storage.cpu(), initial, rtol=0, atol=0, equal_nan=True)
    x.check(x.initial, exact=True)
    y.check(expected)


@pytest.mark.parametrize("rows", (1, 257))
@pytest.mark.parametrize("column_major", [False, True])
def test_blas_gemv_cancellation(rows, column_major, device):
    a = torch.empty((3, rows) if column_major else (rows, 3), device=device)

    if column_major:
        a = a.T

    a.copy_(torch.tensor([1e8, 1.0, -1e8], device=device))
    x = torch.ones(3, device=device)
    y = torch.full((rows,), float("nan"), device=device)

    if is_metax(device, infini.ops.BlasGemv):
        expected = mcblas_gemv(a, x)
    else:
        expected = torch.ones_like(y)

    infini.ops.blas_gemv(a, x, 1.0, 0.0, False, y, stream=get_stream(device))
    assert torch.equal(y.cpu(), expected.cpu())


def test_blas_gemv_preserves_output_on_noop(device):
    a = torch.full((8, 2), float("nan"), device=device)
    x = torch.ones(2, device=device)
    y = Vector(8, 1, device, special_bits=True)
    infini.ops.blas_gemv(a, x, 0.0, 1.0, False, y.tensor, stream=get_stream(device))
    y.check(y.initial, exact=True)


def test_blas_gemv_cpp_empty_matrix(tmp_path, device, monkeypatch):
    device_type = prepare_cpp_test(device, infini.ops.BlasGemv, monkeypatch)
    source = r"""
#include <infini/ops.h>
int main() {
  using namespace infini::ops;
  const Device device{Device::Type::BLAS_DEVICE, 0};
  const auto type = DataType::kFloat32;
  const Tensor a{nullptr, {3, 0}, type, device};
  const Tensor x{nullptr, {0}, type, device};
  // CanMake only inspects metadata, including the default zero row stride.
  float storage[3];
  const Tensor y{storage, {3}, type, device};
  return blas::Gemv::CanMake(Config{}, a, x, 1.f, 0.f, false, y) &&
                 blas::Gemv::CanMake(Config{}, a.T(), x, 1.f, 0.f, true, y)
             ? 0
             : 1;
}
""".replace("BLAS_DEVICE", device_type)
    binary = test_cpp_api._compile_cpp(tmp_path, "blas_gemv_empty", source)
    test_cpp_api._run([str(binary)])


def test_blas_gemv_rejects_invalid_views(device, implementation_index):
    storage = torch.arange(24, dtype=torch.float32, device=device)
    a = storage[:6].view(2, 3)
    x = storage[6:9]
    y = storage[9:11]
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.blas_gemv(a, x, 1.0, 1.0, False, y, **kwargs)
    before = storage.cpu().clone()
    for matrix, trans, out in (
        (a, False, x[1:]),
        (a, False, a[0, :2]),
        (a, True, y),
        (storage.as_strided((2, 3), (2, 1)), False, y),
        (storage.clone().view(4, 6)[::2, ::2], False, y),
    ):
        with pytest.raises(ValueError):
            infini.ops.blas_gemv(matrix, x, 1.0, 1.0, trans, out, **kwargs)
    assert torch.equal(storage.cpu(), before)
