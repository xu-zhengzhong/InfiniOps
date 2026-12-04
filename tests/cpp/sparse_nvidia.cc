#include <cuda_runtime_api.h>
#include <infini/ops.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>

using namespace infini::ops;
using Code = ValidationCode;

#define CHECK(...)                                           \
  do {                                                       \
    if (!(__VA_ARGS__)) {                                    \
      std::cerr << __LINE__ << ": " << #__VA_ARGS__ << '\n'; \
      return 1;                                              \
    }                                                        \
  } while (false)

int main(int argc, char**) {
  const Device gpu{Device::Type::kNvidia};
  Config config;
  config.set_implementation_index(0);
  Handle handle;
  SparseOutputPlan plan;
  std::optional<SparseTensor> input;
  const auto f32 = DataType::kFloat32, i64 = DataType::kInt64;

  // These cases finish during metadata/selection checks, before any device
  // access.
  const auto n = std::size_t{1} + std::numeric_limits<int>::max();
  std::int64_t coord{};
  float value{};
  CHECK(SparseTensor::CreateCoo({1, 1}, {&coord, {2, n}, i64, gpu},
                                {&value, {n}, f32, gpu}, input));
  CHECK(Coalesce::Prepare(handle, config, *input, {}, plan).code ==
        Code::kUnsupportedCapability);
  const auto huge =
      std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t);
  CHECK(SparseTensor::CreateCoo({huge, 0}, {nullptr, {2, 0}, i64, gpu},
                                {nullptr, {0}, f32, gpu}, input));
  CHECK(ToSparseCsr::Prepare(handle, config, *input, {}, plan).code ==
        Code::kIntegerOverflow);
  CHECK(SparseTensor::CreateCoo({1, 1}, {&coord, {2, 1}, i64, gpu},
                                {&value, {1}, f32, gpu}, input));
  const Tensor alias{&value, {1, 1}, f32, gpu};
  CHECK(ToDense::CheckedCall(handle, config, *input, alias).code ==
        Code::kAliasing);
  Config missing;
  missing.set_implementation_index(8);
  CHECK(ToDense::CheckedCall(handle, missing, *input, alias).code ==
        Code::kUnsupportedImplementation);
  SparseFixedPlan fixed;
  SparseEvent done;
  CHECK(done.Query().error.code == Code::kInvalidState);
  CHECK(fixed.Execute(handle, done).code == Code::kInvalidState);
  CHECK(ToDense::Prepare(handle, config, *input, alias, fixed).code ==
        Code::kAliasing);
  CHECK(ToDense::Prepare(handle, missing, *input, alias, fixed).code ==
        Code::kUnsupportedImplementation);
  const Tensor wrong_shape{&value, {1, 2}, f32, gpu};
  CHECK(ToDense::Prepare(handle, config, *input, wrong_shape, fixed).code ==
        Code::kInvalidMetadata);
  fixed.Invalidate();
  CHECK(fixed.Capture(handle).code == Code::kStaleStructure);
  if (argc == 1) return 0;

  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
        cudaSuccess);
  handle.set_stream(stream);
  // Coordinate and value owners outlive the synchronous checked calls.
  std::int64_t* indices;
  float *values, *out;
  CHECK(cudaMalloc(&indices, 4 * sizeof(*indices)) == cudaSuccess);
  CHECK(cudaMalloc(&values, 2 * sizeof(*values)) == cudaSuccess);
  CHECK(cudaMalloc(&out, 2 * sizeof(*out)) == cudaSuccess);
  std::array<std::int64_t, 4> coords{0, 0, 1, 1};
  std::array<float, 2> entries{4, -1};
  CHECK(cudaMemcpyAsync(indices, coords.data(), sizeof(coords),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess);
  CHECK(cudaMemcpyAsync(values, entries.data(), sizeof(entries),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess);
  CHECK(SparseTensor::CreateCoo({1, 2}, {indices, {2, 2}, i64, gpu},
                                {values, {2}, f32, gpu}, input));
  const Tensor dense{out, {1, 2}, f32, gpu};
  CHECK(ToDense::CheckedCall(handle, config, *input, dense));
  CHECK(cudaStreamQuery(stream) == cudaSuccess);
  std::array<float, 2> result;
  CHECK(cudaMemcpy(result.data(), out, sizeof(result),
                   cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(result[0] == 0 && result[1] == 3);
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess);
  CHECK(ToDense::CheckedCall(handle, config, *input, dense).code ==
        Code::kUnsupportedCapability);
  cudaGraph_t graph;
  CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
  CHECK(cudaGraphDestroy(graph) == cudaSuccess);

  CHECK(ToDense::Prepare(handle, config, *input, dense, fixed));
  cudaStream_t other;
  CHECK(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) ==
        cudaSuccess);
  Handle consumer;
  consumer.set_stream(other);
  CHECK(fixed.Execute(consumer, done));
  CHECK(done.WaitOn(handle));
  CHECK(cudaMemcpyAsync(result.data(), out, sizeof(result),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && result[1] == 3);
  CHECK(done.Query() && done.Wait());

  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess);
  CHECK(fixed.Execute(handle, done).code == Code::kUnsupportedCapability);
#ifdef INFINI_OPS_EXPERIMENTAL_SPARSE_CAPTURE
  CHECK(fixed.can_capture());
  CHECK(fixed.Capture(handle));
  CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
  cudaGraphExec_t replay;
  CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0) ==
        cudaSuccess);
  entries[0] = 11;
  CHECK(cudaMemcpyAsync(values, entries.data(), sizeof(entries),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess);
  CHECK(cudaGraphLaunch(replay, stream) == cudaSuccess);
  CHECK(cudaMemcpyAsync(result.data(), out, sizeof(result),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && result[0] == 0 &&
        result[1] == 10);
  CHECK(cudaGraphExecDestroy(replay) == cudaSuccess &&
        cudaGraphDestroy(graph) == cudaSuccess);
#else
  CHECK(!fixed.can_capture());
  CHECK(fixed.Capture(handle).code == Code::kUnsupportedCapability);
  CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
        cudaGraphDestroy(graph) == cudaSuccess);
  entries[0] = 11;
  CHECK(cudaMemcpyAsync(values, entries.data(), sizeof(entries),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess);
#endif

  // Reuse the same index addresses for a new structure only after all readers.
  fixed.Invalidate();
  coords[2] = 0;
  CHECK(cudaMemcpyAsync(indices, coords.data(), sizeof(coords),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess);
  CHECK(fixed.Execute(handle, done).code == Code::kStaleStructure);
  CHECK(ToDense::Prepare(handle, config, *input, dense, fixed));
  CHECK(fixed.Execute(handle, done));
  CHECK(done.WaitOn(consumer));
  CHECK(cudaMemcpyAsync(result.data(), out, sizeof(result),
                        cudaMemcpyDeviceToHost, other) == cudaSuccess);
  CHECK(cudaStreamSynchronize(other) == cudaSuccess && result[0] == 11 &&
        result[1] == -1);
  bool restored = false;
  std::thread release([&] {
    int count{}, device{};
    if (cudaGetDeviceCount(&count) != cudaSuccess) return;
    const int previous = count > 1 ? 1 : 0;
    if (cudaSetDevice(previous) != cudaSuccess) return;
    infini::rt::set_runtime_device_type(Device::Type::kCpu);
    done = {};
    fixed.Invalidate();
    restored = cudaGetDevice(&device) == cudaSuccess && device == previous &&
               infini::rt::runtime_device_type() == Device::Type::kCpu;
  });
  release.join();
  CHECK(restored);
  CHECK(cudaStreamDestroy(other) == cudaSuccess);
  CHECK(cudaFree(out) == cudaSuccess);
  CHECK(cudaFree(values) == cudaSuccess);
  CHECK(cudaFree(indices) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  return 0;
}
