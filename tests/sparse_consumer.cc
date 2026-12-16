#ifndef NDEBUG
#define NDEBUG
#endif
#include <infini/ops.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

namespace {

using namespace infini::ops;
namespace rt = infini::rt::runtime;

static_assert(std::is_same_v<SparseTensor, infini::rt::SparseTensorView>);
static_assert(std::is_same_v<SparseLayout, infini::rt::SparseLayout>);
static_assert(!std::is_convertible_v<SparseTensor, Tensor>);

bool Check(const Device& device, void* storage, rt::Stream stream,
           const std::string& negative) {
  auto* indices = static_cast<std::int32_t*>(storage);
  auto* values = reinterpret_cast<float*>(indices + 3);
  auto* dense = values + 3;
  const Tensor coordinates{indices, {1, 3}, DataType::kInt32, device};
  const Tensor data{values, {3}, DataType::kFloat32, device};
  const Tensor y{dense, {6}, DataType::kFloat32, device};
  const auto view = SparseTensor::Coo(coordinates, data, {6});
  if (!view) return false;
  const auto& x = *view;
  Config config;
  config.set_implementation_index(0);
  Handle handle;
  handle.set_stream(stream);

  // Both capability queries and construction precede index initialization.
  const Tensor wrong{dense, {5}, DataType::kFloat32, device};
  const Tensor metadata{nullptr, {6}, DataType::kFloat32, device};
  if (!SpblasGather::CanMake(config, metadata, x) ||
      !SpblasScatter::CanMake(config, x, metadata) ||
      SpblasGather::CanMake(config, wrong, x) ||
      SpblasScatter::CanMake(config, x, wrong)) {
    return false;
  }
  auto gather = SpblasGather::Make(config, y, x);
  auto scatter = SpblasScatter::Make(x, y);
  if (!gather || !scatter || gather->capture_safe() ||
      scatter->capture_safe() || gather->workspace_size_in_bytes() ||
      scatter->workspace_size_in_bytes()) {
    return false;
  }

  if (negative == "null") {
    (*gather)(handle, metadata, x);
    return false;
  }
  if (negative == "overlap") {
    const Tensor alias{values + 1, {6}, DataType::kFloat32, device};
    (*scatter)(handle, x, alias);
    return false;
  }

  const std::int32_t positions[] = {0, 2, 5};
  const float initial[] = {3, 0, -2, 2, -3, 4, 5, -6, 7};
  const float expected[] = {2, 4, 7, 3, -3, 0, 5, -6, -2};
  auto upload = [&] {
    return rt::Memcpy(indices, positions, sizeof(positions),
                      rt::kMemcpyHostToDevice) == rt::kSuccess &&
           rt::Memcpy(values, initial, sizeof(initial),
                      rt::kMemcpyHostToDevice) == rt::kSuccess;
  };
  float result[9];
  auto download = [&] {
    return rt::StreamSynchronize(stream) == rt::kSuccess &&
           rt::Memcpy(result, values, sizeof(result),
                      rt::kMemcpyDeviceToHost) == rt::kSuccess;
  };

  for (int prepared = 0; prepared < 2; ++prepared) {
    if (!upload() || !CheckSparseTensorInvariants(x, stream)) return false;
    if (prepared) {
      (*gather)(handle, y, x);
    } else {
      SpblasGather::Call(handle, config, y, x);
    }
    if (!download() || !std::equal(result, result + 3, expected) ||
        !std::equal(result + 3, result + 9, initial + 3))
      return false;

    if (!upload()) return false;
    if (prepared) {
      (*scatter)(handle, x, y);
    } else {
      SpblasScatter::Call(handle, config, x, y);
    }
    if (!download() || !std::equal(result, result + 3, initial) ||
        !std::equal(result + 3, result + 9, expected + 3))
      return false;
  }

  // Exercise the implicit configuration and the sparse-first tuning path.
  if (!upload()) return false;
  SpblasGather::Call(handle, Config{}, y, x);
  SpblasScatter::Call(handle, Config{}, x, y);
  if (!download() || !std::equal(result, result + 3, expected) ||
      !std::equal(result + 3, result + 9, initial + 3))
    return false;

  std::int32_t after[3];
  return rt::Memcpy(after, indices, sizeof(after), rt::kMemcpyDeviceToHost) ==
             rt::kSuccess &&
         std::equal(after, after + 3, positions);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const Device device{Device::TypeFromString(argv[1]), 0};
  if (device.type() != Device::Type::kMetax &&
      device.type() != Device::Type::kCambricon)
    return 2;
  infini::rt::set_runtime_device_type(device.type());
  if (rt::SetDevice(0) != rt::kSuccess) return 3;
  void* storage = nullptr;
  if (rt::Malloc(&storage, 12 * sizeof(float)) != rt::kSuccess) return 4;
  rt::Stream stream{};
  if (rt::StreamCreate(&stream) != rt::kSuccess) {
    rt::Free(storage);
    return 5;
  }
  TuningManager::Instance().InitializeFromEnvironment();
  const bool passed = Check(device, storage, stream, argc == 3 ? argv[2] : "");
  const auto sync = rt::StreamSynchronize(stream);
  const auto destroyed = rt::StreamDestroy(stream);
  const auto released = rt::Free(storage);
  if (!passed || sync != rt::kSuccess || destroyed != rt::kSuccess ||
      released != rt::kSuccess)
    return 6;
  std::printf("Sparse vector checks passed on %s, slot 0.\n",
              device.ToString().c_str());
  return 0;
}
