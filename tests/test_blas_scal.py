import infini.ops
import pytest
import torch

from tests import test_cpp_api
from tests.blas_utils import UPDATE_CASES, Vector, prepare_cpp_test
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasScal"):
    pytest.skip("`BlasScal` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", [(n, incx) for n, incx, _ in UPDATE_CASES])
def test_blas_scal(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    alpha = -0.75
    infini.ops.blas_scal(
        alpha,
        x.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x.check(alpha * x.initial.double())


def test_blas_scal_instance(device):
    x = torch.tensor([1.0, -2.0], device=device)
    scale = infini.ops.BlasScal(2.0, x)
    assert scale(2.0, x) is None
    getattr(torch, device).synchronize()
    assert torch.equal(x.cpu(), torch.tensor([2.0, -4.0]))


def test_blas_scal_cpp_api(tmp_path, device, monkeypatch):
    device_type = prepare_cpp_test(device, infini.ops.BlasScal, monkeypatch)
    source = r"""
#define NDEBUG 1
#include <infini/ops.h>

int main() {
  namespace ops = infini::ops;
  namespace rt = infini::rt::runtime;
  using ops::blas::Scal;
  const ops::Device device{ops::Device::Type::BLAS_DEVICE, 0};
  infini::rt::set_runtime_device_type(device.type());
  float data[] = {1, -2};
  void* ptr = nullptr;
  if (rt::SetDevice(0) != rt::kSuccess ||
      rt::Malloc(&ptr, sizeof(data)) != rt::kSuccess ||
      rt::Memcpy(ptr, data, sizeof(data), rt::kMemcpyHostToDevice) !=
          rt::kSuccess) {
    return 1;
  }

  const ops::Tensor x{ptr, {2}, ops::DataType::kFloat32, device};
  const ops::Tensor matrix{ptr, {1, 2}, x.dtype(), device};
  ops::Config config;
  config.set_implementation_index(0);
  if (!Scal::CanMake(ops::Config{}, 2.f, x) || !Scal::CanMake(config, 2.f, x) ||
      Scal::CanMake(config, 2.f, matrix)) {
    return 2;
  }

  auto first = Scal::Make(2.f, x);
  auto second = Scal::Make(config, 3.f, x);
  (*first)(2.f, x);
  (*second)(ops::Handle{}, 3.f, x);
  Scal::Call(4.f, x);
  Scal::Call(ops::Handle{}, config, -0.5f, x);

  if (rt::DeviceSynchronize() != rt::kSuccess ||
      rt::Memcpy(data, ptr, sizeof(data), rt::kMemcpyDeviceToHost) !=
          rt::kSuccess ||
      rt::Free(ptr) != rt::kSuccess) {
    return 3;
  }
  return data[0] == -12 && data[1] == 24 ? 0 : 4;
}
""".replace("BLAS_DEVICE", device_type)
    binary = test_cpp_api._compile_cpp(tmp_path, "blas_scal", source)
    test_cpp_api._run([str(binary)])


def test_blas_scal_rejects_invalid_vectors(device, implementation_index):
    x = torch.ones(8, device=device)

    for invalid in (x.half(), x.view(2, 4), x[:1].expand(8), x[0]):
        with pytest.raises(ValueError):
            infini.ops.blas_scal(
                2.0,
                invalid,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )

    assert torch.equal(x.cpu(), torch.ones(8))
