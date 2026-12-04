#include <mutex>

#include "native/cuda/nvidia/sparse.cuh"

namespace infini::ops::native::nvidia::sparse {

void Event::Create(bool readback, std::size_t known_nnz, bool sorted) {
  known_nnz_ = known_nnz;
  sorted_ = sorted;
  Check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
  if (readback) Check(cudaMallocHost(&host_, sizeof(*host_)));
}

void Event::Record(cudaStream_t stream) {
  Check(cudaEventRecord(event_, stream));
  recorded_ = true;
}

Event::~Event() {
  Cleanup(device_, [&] {
    if (recorded_) (void)cudaEventSynchronize(event_);
    if (event_) (void)cudaEventDestroy(event_);
    if (host_) (void)cudaFreeHost(host_);
  });
}

SparseFinalizeResult Event::Poll(bool wait, std::size_t* nnz) const {
  using State = SparseCompletion;
  try {
    DeviceScope guard(device_);
    const auto result =
        wait ? cudaEventSynchronize(event_) : cudaEventQuery(event_);
    if (!wait && result == cudaErrorNotReady) return {State::kPending, {}};
    Check(result);
    if (host_ && host_->code)
      return {State::kFailed,
              {static_cast<ValidationCode>(host_->code), host_->component,
               host_->position, 0}};
    if (sorted_ && (host_->groups < 1 ||
                    static_cast<std::size_t>(host_->groups) > known_nnz_))
      return {State::kFailed, {ValidationCode::kExecutionFailure}};
    if (nnz) *nnz = sorted_ ? std::size_t(host_->groups) : known_nnz_;
    return {State::kSuccess, {}};
  } catch (CudaFailure failure) {
    return {State::kFailed, Failure(failure.error)};
  }
}

ValidationResult Event::WaitOn(const Handle& consumer) const {
  try {
    DeviceScope guard(device_);
    Check(cudaStreamWaitEvent(static_cast<cudaStream_t>(consumer.stream()),
                              event_, 0));
    return {};
  } catch (CudaFailure failure) {
    return Failure(failure.error);
  }
}

}  // namespace infini::ops::native::nvidia::sparse

namespace infini::ops {
ValidationResult detail::SparseOutsideCapture(int device, void* stream) {
  using namespace native::nvidia::sparse;
  try {
    DeviceScope guard(device);
    OutsideCapture(static_cast<cudaStream_t>(stream));
    return {};
  } catch (CudaFailure failure) {
    return Failure(failure.error);
  }
}

namespace {
using namespace native::nvidia::sparse;

class FixedGraph final : public detail::SparseFixedCommands {
 public:
  explicit FixedGraph(int device) : device_(device) {}
  ~FixedGraph() override {
    Cleanup(device_, [&] {
      if (exec_) (void)cudaGraphExecDestroy(exec_);
      if (graph_) (void)cudaGraphDestroy(graph_);
    });
  }

  ValidationResult Build(const NvidiaSparseFixedProvider::Work& work) {
    // A private stream also permits preparation from the legacy default
    // stream. Capture records the exact bound commands without writing out.
    struct Stream {
      cudaStream_t value{};
      ~Stream() {
        if (value) (void)cudaStreamDestroy(value);
      }
    } capture;
    Check(cudaStreamCreateWithFlags(&capture.value, cudaStreamNonBlocking));
    Check(cudaStreamBeginCapture(capture.value,
                                 cudaStreamCaptureModeThreadLocal));
    ValidationResult result;
    try {
      result = work(capture.value);
    } catch (...) {
      (void)cudaStreamEndCapture(capture.value, &graph_);
      throw;
    }
    Check(cudaStreamEndCapture(capture.value, &graph_));
    if (!result) return result;
    Check(cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0));
    return {};
  }

  ValidationResult Execute(const Handle& handle,
                           SparseEvent& done) const override {
    try {
      DeviceScope guard(device_);
      auto stream = static_cast<cudaStream_t>(handle.stream());
      return Submit(device_, stream, done, false, 0, false, [&](Diagnostic*) {
        std::lock_guard<std::mutex> lock(mutex_);
        Check(cudaGraphLaunch(exec_, stream));
      });
    } catch (CudaFailure failure) {
      return Failure(failure.error);
    } catch (const std::bad_alloc&) {
      return {ValidationCode::kAllocationFailure};
    }
  }

  bool CanCapture() const override {
#ifdef INFINI_OPS_EXPERIMENTAL_SPARSE_CAPTURE
    return true;
#else
    return false;
#endif
  }

  ValidationResult Capture(const Handle& handle) const override {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      DeviceScope guard(device_);
      auto stream = static_cast<cudaStream_t>(handle.stream());
      cudaStreamCaptureStatus capture;
      cudaGraph_t parent{};
      const cudaGraphNode_t* dependencies{};
      std::size_t count{};
      Check(cudaStreamGetCaptureInfo(stream, &capture, nullptr, &parent,
                                     &dependencies, &count));
      if (capture != cudaStreamCaptureStatusActive)
        return {ValidationCode::kInvalidState};
      cudaGraphNode_t node{};
      Check(cudaGraphAddChildGraphNode(&node, parent, dependencies, count,
                                       graph_));
      Check(cudaStreamUpdateCaptureDependencies(
          stream, &node, 1, cudaStreamSetCaptureDependencies));
      return {};
    } catch (CudaFailure failure) {
      return Failure(failure.error);
    }
  }

 private:
  int device_;
  mutable std::mutex mutex_;
  cudaGraph_t graph_{};
  cudaGraphExec_t exec_{};
};
}  // namespace

ValidationResult NvidiaSparseFixedProvider::Bind(SparseFixedPlan& plan,
                                                 int device, const Work& work) {
  auto graph = std::make_unique<FixedGraph>(device);
  auto status = graph->Build(work);
  if (status) plan.commands_ = std::move(graph);
  return status;
}
}  // namespace infini::ops
