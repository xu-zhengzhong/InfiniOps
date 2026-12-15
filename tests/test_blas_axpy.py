import infini.ops
import pytest
import torch

from tests import test_cpp_api
from tests.blas_utils import (
    UPDATE_CASES,
    Vector,
    check_wrong_device,
    is_metax,
    prepare_cpp_test,
)
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasAxpy"):
    pytest.skip("`BlasAxpy` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
def test_blas_axpy(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device)
    y = Vector(n, incy, device)
    alpha = -1.25
    result = infini.ops.blas_axpy(
        x.tensor,
        alpha,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert result is None
    x.check(x.initial, exact=True)
    y.check(alpha * x.initial.double() + y.initial.double())


def test_blas_axpy_zero_alpha(device, implementation_index):
    x = torch.full((33,), float("nan"), device=device)
    y = Vector(33, 2, device, special_bits=True)
    infini.ops.blas_axpy(
        x,
        0.0,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    y.check(y.initial, exact=True)


def test_blas_axpy_rejects_negative_view(device, implementation_index):
    z = torch.tensor([1j, 2j], dtype=torch.complex64).to(device)
    x = z.conj().imag
    y = torch.tensor([1.0, 0.0], device=device)
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    assert x.is_neg()

    # Warm the cache with the same pointer and layout as the negative view.
    infini.ops.blas_axpy(z.imag, 2.0, y, **kwargs)
    assert torch.equal(y.cpu(), torch.tensor([3.0, 4.0]))
    prepared = infini.ops.BlasAxpy(z.imag, 2.0, y)

    with pytest.raises(ValueError, match="is_neg"):
        infini.ops.blas_axpy(x, 2.0, y, **kwargs)

    with pytest.raises(ValueError, match="is_neg"):
        prepared(x, 2.0, y)

    assert torch.equal(y.cpu(), torch.tensor([3.0, 4.0]))
    assert torch.equal(z.imag.cpu(), torch.tensor([1.0, 2.0]))


def test_blas_axpy_rejects_cpu_output(device, implementation_index):
    x = torch.ones(8, device=device)
    y = torch.zeros(8, device="cpu")

    with pytest.raises(ValueError):
        infini.ops.blas_axpy(x, 1.0, y, implementation_index=implementation_index)

    assert torch.equal(y, torch.zeros_like(y))


@pytest.mark.parametrize("n, alpha", [(8, 1.0), (8, 0.0), (0, 1.0)])
def test_blas_axpy_device_checks(n, alpha, device, implementation_index):
    x = torch.ones(n, device=device)
    y = torch.zeros_like(x)
    check_wrong_device(
        infini.ops.BlasAxpy, infini.ops.blas_axpy, (x, alpha, y), implementation_index
    )


def test_blas_axpy_metax_devices(device):
    if not is_metax(device, infini.ops.BlasAxpy) or torch.cuda.device_count() < 2:
        pytest.skip("requires two MetaX devices")

    x = torch.ones(8, device=device)
    y = torch.zeros_like(x)
    infini.ops.blas_axpy(x, 1.0, y, stream=get_stream(device))

    with torch.cuda.device(1 if x.device.index == 0 else 0):
        other_x = torch.ones(8, device=device)
        other_y = torch.zeros_like(other_x)

        with pytest.raises(ValueError):
            infini.ops.blas_axpy(x, 1.0, y)

        with pytest.raises(ValueError):
            infini.ops.blas_axpy(other_x, 1.0, y)

        infini.ops.blas_axpy(other_x, 2.0, other_y, stream=get_stream(device))
        assert torch.equal(other_y.cpu(), torch.full((8,), 2.0))

    infini.ops.blas_axpy(x, 3.0, y, stream=get_stream(device))
    assert torch.equal(y.cpu(), torch.full((8,), 4.0))


def test_blas_axpy_metax_pointer_modes(device):
    if not all(
        is_metax(device, getattr(infini.ops, name, None))
        for name in ("BlasAxpy", "BlasAsum", "BlasRotm")
    ):
        pytest.skip("requires MetaX AXPY, ASUM and ROTM")

    x = torch.ones(8, device=device)
    y = torch.zeros_like(x)
    out = torch.empty((), device=device)
    swap = torch.tensor([-1.0, 0.0, 1.0, 1.0, 0.0], device=device)
    stream = get_stream(device)
    infini.ops.blas_axpy(x, 2.0, y, stream=stream)
    infini.ops.blas_asum(y, out, stream=stream)
    infini.ops.blas_axpy(x, 1.0, y, stream=stream)
    infini.ops.blas_rotm(swap, x, y, stream=stream)
    infini.ops.blas_axpy(x, 2.0, y, stream=stream)
    assert out.item() == 16.0
    assert torch.equal(x.cpu(), torch.full((8,), 3.0))
    assert torch.equal(y.cpu(), torch.full((8,), 7.0))


@pytest.mark.parametrize("stride, offset", [(1, 0), (1, 1), (2, 1)])
def test_blas_axpy_rechecks_overlap_on_cache_hit(
    stride, offset, device, implementation_index
):
    storage = torch.arange(32, device=device, dtype=torch.float32)
    x = storage[: 8 * stride : stride]
    y = storage[16 : 16 + 8 * stride : stride]
    kwargs = dict(stream=get_stream(device), implementation_index=implementation_index)
    infini.ops.blas_axpy(x, 2.0, y, **kwargs)
    before = storage.cpu().clone()
    prepared = infini.ops.BlasAxpy(x, 2.0, y)
    overlap = storage[offset : offset + 8 * stride : stride]

    with pytest.raises(ValueError):
        infini.ops.blas_axpy(x, 2.0, overlap, **kwargs)

    with pytest.raises(ValueError):
        prepared(x, 2.0, overlap)

    assert torch.equal(storage.cpu(), before)


def test_blas_axpy_rebinds_stream(device, implementation_index):
    if device != "mlu" and not is_metax(device, infini.ops.BlasAxpy):
        pytest.skip("requires Cambricon or MetaX streams")

    accelerator = getattr(torch, device)
    x = torch.ones(32, device=device)
    y = torch.zeros_like(x)
    infini.ops.blas_axpy(x, 2.0, y, stream=get_stream(device))
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())
    # Delay the original queue. A cached launch there would run after `mul_`.
    accelerator._sleep(50_000_000)

    with accelerator.stream(stream):
        infini.ops.blas_axpy(
            x,
            2.0,
            y,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
        y.mul_(3.0)

    accelerator.synchronize()
    assert torch.equal(y.cpu(), torch.full((32,), 12.0))


def test_blas_axpy_cpp_api(tmp_path, device, monkeypatch):
    device_type = prepare_cpp_test(device, infini.ops.BlasAxpy, monkeypatch)
    source = r"""
#define NDEBUG 1
#include <infini/ops.h>

#include <cstdint>
#include <stdexcept>

int main() {
  namespace ops = infini::ops;
  namespace rt = infini::rt::runtime;
  const ops::Device device{ops::Device::Type::BLAS_DEVICE, 0};
  infini::rt::set_runtime_device_type(device.type());
  float data[] = {2, 3, 4, 5};
  void* ptr = nullptr;
  if (rt::SetDevice(0) != rt::kSuccess ||
      rt::Malloc(&ptr, sizeof(data)) != rt::kSuccess ||
      rt::Memcpy(ptr, data, sizeof(data), rt::kMemcpyHostToDevice) !=
          rt::kSuccess)
    return 1;
  const auto fp32 = ops::DataType::kFloat32;
  const ops::Tensor x{ptr, {2}, fp32, device};
  const ops::Tensor y{static_cast<float*>(ptr) + 2, {2}, fp32, device};
  ops::Config config;
  config.set_implementation_index(0);
  if (!ops::blas::Axpy::CanMake(config, x, 1.f, y) ||
      ops::blas::Axpy::CanMake(config, x, 1.f, x) ||
      ops::blas::Axpy::CanMake(
          config, ops::Tensor{ptr, {2}, fp32, device, {-1}}, 1.f, y) ||
      ops::blas::Axpy::CanMake(
          config, ops::Tensor{ptr, {2}, fp32, device, {PTRDIFF_MAX}}, 1.f, y))
    return 2;
  if (device.type() == ops::Device::Type::kMetax) {
    const ops::Tensor::Stride large =
        static_cast<ops::Tensor::Stride>(INT32_MAX) + 1;
    const ops::Tensor single{static_cast<float*>(ptr) + 2, {1}, fp32, device};
    if (ops::blas::Axpy::CanMake(
            config, ops::Tensor{ptr, {1}, fp32, device, {large}}, 1.f, single))
      return 6;
  }
  ops::blas::Axpy::Call(x, 2.f, y);
  ops::blas::Axpy::Call(ops::Handle{}, config, x, -1.f, y);
  auto prepared = ops::blas::Axpy::Make(x, 1.f, y);
  try {
    (*prepared)(ops::Handle{}, ops::Tensor{ptr, {1}, fp32, device}, 1.f,
                ops::Tensor{static_cast<float*>(ptr) + 2, {1}, fp32, device});
    return 3;
  } catch (const std::invalid_argument&) {
  }
  if (rt::DeviceSynchronize() != rt::kSuccess ||
      rt::Memcpy(data, ptr, sizeof(data), rt::kMemcpyDeviceToHost) !=
          rt::kSuccess ||
      rt::Free(ptr) != rt::kSuccess)
    return 4;
  return data[0] == 2 && data[1] == 3 && data[2] == 6 && data[3] == 8 ? 0 : 5;
}
""".replace("BLAS_DEVICE", device_type)
    binary = test_cpp_api._compile_cpp(tmp_path, "blas_axpy", source)
    test_cpp_api._run([str(binary)])
