import infini.ops
import pytest
import torch

from tests import test_cpp_api
from tests.blas_utils import UPDATE_CASES, Vector, prepare_cpp_test
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasRot"):
    pytest.skip("`BlasRot` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
def test_blas_rot(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device)
    y = Vector(n, incy, device)
    c, s = 0.6, -0.8
    infini.ops.blas_rot(
        c,
        s,
        x.tensor,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x0, y0 = x.initial.double(), y.initial.double()
    x.check(c * x0 + s * y0)
    y.check(c * y0 - s * x0)


def test_blas_rot_instance(device):
    x = torch.tensor([1.0, -2.0], device=device)
    y = torch.tensor([3.0, 4.0], device=device)
    rotate = infini.ops.BlasRot(0.0, 1.0, x, y)
    assert rotate(0.0, 1.0, x, y) is None
    getattr(torch, device).synchronize()
    assert torch.equal(x.cpu(), torch.tensor([3.0, 4.0]))
    assert torch.equal(y.cpu(), torch.tensor([-1.0, 2.0]))


def test_blas_rot_cpp_api(tmp_path, device, monkeypatch):
    device_type = prepare_cpp_test(device, infini.ops.BlasRot, monkeypatch)
    source = r"""
#define NDEBUG 1
#include <infini/ops.h>

int main() {
  namespace ops = infini::ops;
  namespace rt = infini::rt::runtime;
  using ops::blas::Rot;
  const ops::Device device{ops::Device::Type::BLAS_DEVICE, 0};
  infini::rt::set_runtime_device_type(device.type());
  float data[] = {1, -2, 3, 4};
  void* ptr = nullptr;
  if (rt::SetDevice(0) != rt::kSuccess ||
      rt::Malloc(&ptr, sizeof(data)) != rt::kSuccess ||
      rt::Memcpy(ptr, data, sizeof(data), rt::kMemcpyHostToDevice) !=
          rt::kSuccess) {
    return 1;
  }

  const ops::Tensor x{ptr, {2}, ops::DataType::kFloat32, device};
  const ops::Tensor y{static_cast<float*>(ptr) + 2, {2}, x.dtype(), device};
  ops::Config config;
  config.set_implementation_index(0);
  if (!Rot::CanMake(ops::Config{}, 0.f, 1.f, x, y) ||
      !Rot::CanMake(config, 0.f, 1.f, x, y) ||
      Rot::CanMake(config, 0.f, 1.f, x, x)) {
    return 2;
  }

  // Three quarter turns and a half turn produce one net quarter turn.
  auto first = Rot::Make(0.f, 1.f, x, y);
  auto second = Rot::Make(config, 0.f, 1.f, x, y);
  (*first)(0.f, 1.f, x, y);
  (*second)(ops::Handle{}, 0.f, 1.f, x, y);
  Rot::Call(0.f, 1.f, x, y);
  Rot::Call(ops::Handle{}, config, -1.f, 0.f, x, y);

  if (rt::DeviceSynchronize() != rt::kSuccess ||
      rt::Memcpy(data, ptr, sizeof(data), rt::kMemcpyDeviceToHost) !=
          rt::kSuccess ||
      rt::Free(ptr) != rt::kSuccess) {
    return 3;
  }
  return data[0] == 3 && data[1] == 4 && data[2] == -1 && data[3] == 2 ? 0 : 4;
}
""".replace("BLAS_DEVICE", device_type)
    binary = test_cpp_api._compile_cpp(tmp_path, "blas_rot", source)
    test_cpp_api._run([str(binary)])


def test_blas_rot_rejects_overlapping_writes(device, implementation_index):
    x = torch.ones(16, device=device)

    with pytest.raises(ValueError):
        infini.ops.blas_rot(
            0.0,
            1.0,
            x,
            x,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
