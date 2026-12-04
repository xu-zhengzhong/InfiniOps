#ifndef INFINI_OPS_SPARSE_EXECUTION_H_
#define INFINI_OPS_SPARSE_EXECUTION_H_

#include <memory>

#include "config.h"
#include "handle.h"
#include "sparse.h"

namespace infini::ops {

enum class SparseCompletion { kPending, kSuccess, kFailed };

struct [[nodiscard]] SparseFinalizeResult {
  SparseCompletion state;
  ValidationResult error;

  constexpr explicit operator bool() const {
    return state == SparseCompletion::kSuccess;
  }
};

namespace detail {
#ifdef WITH_NVIDIA
// Called before allocating Python output buffers or inspecting a version
// change.
ValidationResult SparseOutsideCapture(int device, void* stream);
#endif
struct SparseEventBackend {
  virtual ~SparseEventBackend() = default;
  virtual SparseFinalizeResult Poll(bool wait, std::size_t* nnz) const = 0;
  virtual ValidationResult WaitOn(const Handle& consumer) const = 0;
};
}  // namespace detail

// Completion of one submission. Destroying the event drains outstanding work.
class SparseEvent {
 public:
  SparseEvent() = default;
  explicit SparseEvent(std::unique_ptr<detail::SparseEventBackend> backend)
      : backend_(std::move(backend)) {}

  explicit operator bool() const { return bool(backend_); }
  SparseFinalizeResult Query(std::size_t* actual_nnz = nullptr) const {
    return Poll(false, actual_nnz);
  }
  SparseFinalizeResult Wait(std::size_t* actual_nnz = nullptr) const {
    return Poll(true, actual_nnz);
  }
  // Enqueue a dependency on another stream on the same device. This does
  // not confirm that an operation produced a successful result.
  ValidationResult WaitOn(const Handle& consumer) const {
    if (!backend_) return {ValidationCode::kInvalidState};
    return backend_->WaitOn(consumer);
  }

 private:
  SparseFinalizeResult Poll(bool wait, std::size_t* nnz) const {
    if (!backend_)
      return {SparseCompletion::kFailed, {ValidationCode::kInvalidState}};
    return backend_->Poll(wait, nnz);
  }
  std::unique_ptr<detail::SparseEventBackend> backend_;
};

namespace detail {
struct SparseFixedCommands {
  virtual ~SparseFixedCommands() = default;
  virtual bool CanCapture() const = 0;
  virtual ValidationResult Execute(const Handle&, SparseEvent&) const = 0;
  virtual ValidationResult Capture(const Handle&) const = 0;
};
}  // namespace detail

// A checked, caller-owned binding of one operation to fixed storage. Keep
// every address and the index contents stable through all executions, including
// replays of an enclosing graph. Values may be updated in stream order.
class SparseFixedPlan {
 public:
  // End the structure's stability period before mutation or storage reuse.
  void Invalidate() {
    commands_.reset();
    status_ = {ValidationCode::kStaleStructure};
  }
  ValidationResult Execute(const Handle& handle, SparseEvent& done) const {
    if (!commands_) return status_;
    return commands_->Execute(handle, done);
  }
  bool can_capture() const { return commands_ && commands_->CanCapture(); }
  // Add the prepared commands to an active capture. The graph owner retains
  // the bound buffers until its last replay finishes.
  ValidationResult Capture(const Handle& handle) const {
    if (!commands_) return status_;
    if (!can_capture()) return {ValidationCode::kUnsupportedCapability};
    return commands_->Capture(handle);
  }

 private:
  friend class ToDense;
  friend class SparseMm;
  friend class ToSparseCoo;
  friend class SparseSampledAddmm;
  friend struct NvidiaSparseFixedProvider;

  template <class Op, class... Args>
  ValidationResult Prepare(const Handle& handle, const Config& config,
                           const SparseTensor& input, const Args&... args) {
    commands_.reset();
    status_ = {ValidationCode::kInvalidState};
    if (input.device().type() != Device::Type::kNvidia)
      return {ValidationCode::kUnsupportedCapability};
    return Op::CheckedCall(handle, config, input, args..., this);
  }
  std::unique_ptr<detail::SparseFixedCommands> commands_;
  ValidationResult status_{ValidationCode::kInvalidState};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_SPARSE_EXECUTION_H_
