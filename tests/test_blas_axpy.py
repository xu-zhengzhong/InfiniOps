import infini.ops
import pytest
import torch

from tests import test_cpp_api
from tests.blas_utils import VECTOR_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasAxpy"):
    pytest.skip("BlasAxpy is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", VECTOR_CASES)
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


def test_blas_axpy_device_checks(device, implementation_index):
    x = torch.ones(8, device=device)
    y = torch.zeros_like(x)
    kwargs = dict(implementation_index=implementation_index)
    with pytest.raises(ValueError):
        infini.ops.blas_axpy(x, 1.0, y.cpu(), **kwargs)
    if device == "mlu" and torch.mlu.device_count() > 1:
        with torch.mlu.device(1):
            with pytest.raises(ValueError):
                infini.ops.blas_axpy(x, 1.0, y, **kwargs)
    assert torch.equal(y.cpu(), torch.zeros(8))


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
    with pytest.raises(ValueError):
        infini.ops.blas_axpy(
            x, 2.0, storage[offset : offset + 8 * stride : stride], **kwargs
        )
    assert torch.equal(storage.cpu(), before)


def test_blas_axpy_rebinds_stream(device, implementation_index):
    if device != "mlu":
        pytest.skip("requires Cambricon streams")

    x = torch.ones(32, device=device)
    y = torch.zeros_like(x)
    infini.ops.blas_axpy(x, 2.0, y, stream=get_stream(device))
    stream = torch.mlu.Stream()
    stream.wait_stream(torch.mlu.current_stream())
    # Delay the original queue. A cached launch there would run after mul_.
    torch.mlu._sleep(50_000_000)
    with torch.mlu.stream(stream):
        infini.ops.blas_axpy(
            x,
            2.0,
            y,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
        y.mul_(3.0)
    torch.mlu.synchronize()
    assert torch.equal(y.cpu(), torch.full((32,), 12.0))


def test_blas_axpy_cpp_api(tmp_path, device):
    if device != "mlu":
        pytest.skip("requires Cambricon")
    source = r"""
#define NDEBUG 1
#include <infini/ops.h>
#include <cstdint>
#include <stdexcept>

int main() {
  using namespace infini::ops;
  namespace rt = infini::rt::runtime;
  const Device device{Device::Type::kCambricon, 0};
  infini::rt::set_runtime_device_type(device.type());
  float data[] = {2, 3, 4, 5};
  void* ptr = nullptr;
  if (rt::SetDevice(0) != rt::kSuccess ||
      rt::Malloc(&ptr, sizeof(data)) != rt::kSuccess ||
      rt::Memcpy(ptr, data, sizeof(data), rt::kMemcpyHostToDevice) != rt::kSuccess)
    return 1;
  const auto fp32 = DataType::kFloat32;
  const Tensor x{ptr, {2}, fp32, device};
  const Tensor y{static_cast<float*>(ptr) + 2, {2}, fp32, device};
  Config config;
  config.set_implementation_index(0);
  if (!blas::Axpy::CanMake(config, x, 1.f, y) ||
      blas::Axpy::CanMake(config, x, 1.f, x) ||
      blas::Axpy::CanMake(config, Tensor{ptr, {2}, fp32, device, {-1}}, 1.f, y) ||
      blas::Axpy::CanMake(config, Tensor{ptr, {2}, fp32, device, {PTRDIFF_MAX}}, 1.f, y))
    return 2;
  blas::Axpy::Call(x, 2.f, y);
  blas::Axpy::Call(Handle{}, config, x, -1.f, y);
  auto prepared = blas::Axpy::Make(x, 1.f, y);
  try {
    (*prepared)(Handle{}, Tensor{ptr, {1}, fp32, device}, 1.f,
                Tensor{static_cast<float*>(ptr) + 2, {1}, fp32, device});
    return 3;
  } catch (const std::invalid_argument&) {
  }
  if (rt::DeviceSynchronize() != rt::kSuccess ||
      rt::Memcpy(data, ptr, sizeof(data), rt::kMemcpyDeviceToHost) != rt::kSuccess ||
      rt::Free(ptr) != rt::kSuccess) return 4;
  return data[0] == 2 && data[1] == 3 && data[2] == 6 && data[3] == 8 ? 0 : 5;
}
"""
    binary = test_cpp_api._compile_cpp(tmp_path, "blas_axpy", source)
    test_cpp_api._run([str(binary)])
