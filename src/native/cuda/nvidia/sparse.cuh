#ifndef INFINI_OPS_NVIDIA_SPARSE_CUH_
#define INFINI_OPS_NVIDIA_SPARSE_CUH_

#include <cuda_runtime.h>

#include <algorithm>
#include <functional>

#include "common/sparse_buffers.h"

namespace infini::ops::native::nvidia::sparse {

constexpr int kThreads = 256;

inline int Blocks(std::size_t n) {
  return static_cast<int>(
      std::min<std::size_t>((n + kThreads - 1) / kThreads, 65535));
}

__device__ inline std::size_t Thread() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ inline std::size_t Step() {
  return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

struct CudaFailure {
  cudaError_t error;
};

inline void Check(cudaError_t error) {
  if (error != cudaSuccess) throw CudaFailure{error};
}

inline ValidationResult Failure(cudaError_t error) {
  if (error == cudaErrorMemoryAllocation)
    return {ValidationCode::kAllocationFailure};
  if (error == cudaErrorStreamCaptureImplicit ||
      error == cudaErrorStreamCaptureUnsupported)
    return {ValidationCode::kUnsupportedCapability};
  return {ValidationCode::kExecutionFailure};
}

// One diagnostic per invocation. The winning thread writes position and
// component. The host observes all fields only after stream completion.
struct Diagnostic {
  int code;
  ValidationComponent component;
  std::size_t position;
  int groups;  // DeviceSelect count for dynamic sorted COO (N <= INT_MAX).
};

void EnqueueValidation(const SparseTensor& input, cudaStream_t stream,
                       Diagnostic* scratch);

ValidationResult Validate(const SparseTensor& input, cudaStream_t stream,
                          Diagnostic* scratch);

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    Check(cudaGetDevice(&previous_));
    changed_ = previous_ != device;
    if (changed_) Check(cudaSetDevice(device));
  }
  ~DeviceScope() {
    if (changed_) (void)cudaSetDevice(previous_);
  }

 private:
  int previous_{};
  bool changed_{};
};

inline void OutsideCapture(cudaStream_t stream) {
  cudaStreamCaptureStatus capture;
  Check(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw CudaFailure{cudaErrorStreamCaptureUnsupported};
}

// Run cleanup on the allocation device, including from a different host thread.
// CUDA calls here do not change InfiniRT's thread-local backend selection.
template <class F>
void Cleanup(int device, F release) noexcept {
  try {
    DeviceScope guard(device);
    release();
  } catch (CudaFailure) {
    // The CUDA context can already be gone during process shutdown.
  }
}

class Event final : public detail::SparseEventBackend {
 public:
  explicit Event(int device) : device_(device) {}
  ~Event() override;
  SparseFinalizeResult Poll(bool wait, std::size_t* nnz) const override;
  ValidationResult WaitOn(const Handle& consumer) const override;

  // Called with device selected. Allocate everything before launching work.
  void Create(bool readback, std::size_t known_nnz, bool sorted);
  Diagnostic* host() const { return host_; }
  void Record(cudaStream_t stream);

 private:
  int device_;
  cudaEvent_t event_{};
  Diagnostic* host_{};
  std::size_t known_nnz_{};
  bool sorted_{}, recorded_{};
};

// The caller has selected the device. On partial submission, drain the stream
// before any borrowed resource or pinned host destination can be released.
template <class Work>
ValidationResult Submit(int device, cudaStream_t stream, SparseEvent& done,
                        bool readback, std::size_t known_nnz, bool sorted,
                        Work work) {
  OutsideCapture(stream);
  if (done && done.Query().state == SparseCompletion::kPending)
    return {ValidationCode::kInvalidState};
  auto event = std::make_unique<Event>(device);
  event->Create(readback, known_nnz, sorted);
  try {
    work(event->host());
    event->Record(stream);
  } catch (...) {
    (void)cudaStreamSynchronize(stream);
    throw;
  }
  done = SparseEvent(std::move(event));
  return {};
}

template <typename Work>
ValidationResult WithInput(void* raw_stream, const SparseTensor& input,
                           Diagnostic* scratch, Work work) {
  try {
    DeviceScope guard(input.device().index());
    auto stream = static_cast<cudaStream_t>(raw_stream);
    OutsideCapture(stream);
    try {
      auto status = Validate(input, stream, scratch);
      if (status) status = work(stream);
      Check(cudaStreamSynchronize(stream));
      return status;
    } catch (...) {
      // Drain earlier successful launches before releasing borrowed buffers.
      (void)cudaStreamSynchronize(stream);
      throw;
    }
  } catch (CudaFailure failure) {
    return Failure(failure.error);
  }
}

template <typename T>
const T* Read(const Tensor& tensor) {
  return static_cast<const T*>(tensor.data());
}

template <typename T>
T* Write(Tensor tensor) {
  return static_cast<T*>(tensor.data());
}

template <typename F>
void VisitTypes(const SparseTensor& input, F f) {
  if (input.index_dtype() == DataType::kInt32) {
    if (input.dtype() == DataType::kFloat32)
      f(std::int32_t{}, float{});
    else
      f(std::int32_t{}, double{});
  } else {
    if (input.dtype() == DataType::kFloat32)
      f(std::int64_t{}, float{});
    else
      f(std::int64_t{}, double{});
  }
}

inline void Copy(const Tensor& src, const Tensor& dst, cudaStream_t stream) {
  const auto bytes = src.numel() * src.element_size();
  if (bytes)
    Check(cudaMemcpyAsync(Write<void>(dst), src.data(), bytes,
                          cudaMemcpyDeviceToDevice, stream));
}

}  // namespace infini::ops::native::nvidia::sparse

namespace infini::ops {

struct NvidiaSparseFixedProvider {
  using Work = std::function<ValidationResult(cudaStream_t)>;
  static ValidationResult Bind(SparseFixedPlan& plan, int device,
                               const Work& work);
};

template <class Work>
ValidationResult WithFixedInput(const Handle& handle, const SparseTensor& input,
                                SparseFixedPlan* plan, Work work) {
  return native::nvidia::sparse::WithInput(
      handle.stream(), input, nullptr, [&](cudaStream_t stream) {
        if (plan)
          return NvidiaSparseFixedProvider::Bind(*plan, input.device().index(),
                                                 work);
        return work(stream);
      });
}
}  // namespace infini::ops

#endif
