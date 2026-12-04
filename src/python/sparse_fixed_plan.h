#ifndef INFINI_OPS_PYTHON_SPARSE_FIXED_PLAN_H_
#define INFINI_OPS_PYTHON_SPARSE_FIXED_PLAN_H_

#include <functional>

#include "common/sparse_buffers.h"
#include "python/sparse_import.h"

namespace infini::ops {

class PythonSparseFixedPlan;

struct PythonSparseSubmission {
  std::shared_ptr<PythonSparseFixedPlan> owner;
  SparseEvent done;  // Drain before releasing the plan and its Python owners.
};

inline bool SameSparseBinding(const Tensor& a, const Tensor& b) {
  return a.data() == b.data() && a.shape() == b.shape() &&
         a.strides() == b.strides() && a.dtype() == b.dtype() &&
         a.device() == b.device();
}

inline bool SameSparseBinding(const SparseTensor& a, const SparseTensor& b) {
  if (a.layout() != b.layout() || a.shape() != b.shape()) return false;
  const detail::SparseComponents x(a), y(b);
  if (!SameSparseBinding(*x.indices, *y.indices) ||
      !SameSparseBinding(*x.values, *y.values))
    return false;
  if (x.columns) return SameSparseBinding(*x.columns, *y.columns);
  bool first{}, second{};
  (void)a.is_coalesced(first);
  (void)b.is_coalesced(second);
  return first == second;
}

class PythonSparseFixedPlan
    : public std::enable_shared_from_this<PythonSparseFixedPlan> {
 public:
  explicit PythonSparseFixedPlan(std::optional<std::uintptr_t> stream)
      : owners_(stream) {}
  const Handle& handle() const { return owners_.handle(); }
  Handle CurrentHandle() const { return owners_.CurrentHandle(); }
  SparseFixedPlan& plan() { return plan_; }

  template <class T, class PyArg>
  T Import(const PyArg& tensor, std::size_t argument, bool out_only = false) {
    auto bound = owners_.Import<T>(tensor, argument, /*out_only=*/true);
    checks_.emplace_back([tensor, bound, argument](PythonSparseCall& call) {
      const auto now = call.Import<T>(tensor, argument, /*out_only=*/true);
      return SameSparseBinding(bound, now);
    });
    if constexpr (std::is_same_v<T, SparseTensor>) {
      if (!out_only) {
        input_ = tensor;
        if (!input_.attr("is_inference")().cast<bool>())
          version_ = input_.attr("_version").cast<std::uint64_t>();
      }
    }
    return bound;
  }

  // Only snapshot after the provider accepted the slot, metadata, aliases and
  // index contents. Component views share the sparse parent's version counter.
  // A later version bump can be a values-only update.
  void RememberStructure() {
    if (!version_) return;
    auto torch = py::module_::import("torch");
    auto stream =
        torch.attr("cuda").attr("current_stream")(input_.attr("device"));
    try {
      if (detail::GetPythonLayout(input_) == detail::PythonLayout::kCoo)
        SaveIndices("_indices");
      else {
        SaveIndices("crow_indices");
        SaveIndices("col_indices");
      }
    } catch (py::error_already_set& error) {
      stream.attr("synchronize")();
      if (error.matches(torch.attr("OutOfMemoryError")))
        detail::RaiseSparseError({ValidationCode::kAllocationFailure});
      throw;
    } catch (...) {
      stream.attr("synchronize")();
      throw;
    }
    stream.attr("synchronize")();
    if (input_.attr("_version").cast<std::uint64_t>() != *version_) Stale();
  }

  std::unique_ptr<PythonSparseSubmission> Execute() {
    const Handle current = CurrentHandle();
    owners_.OutsideCapture(current);
    CheckBinding(false);
    auto submission = std::make_unique<PythonSparseSubmission>();
    submission->owner = shared_from_this();
    CheckSparseResult(plan_.Execute(current, submission->done));
    return submission;
  }

  void Capture() {
    if (!plan_.can_capture()) {
      CheckSparseResult(plan_.Capture(CurrentHandle()));
      return;
    }
    CheckBinding(true);
    CheckSparseResult(plan_.Capture(CurrentHandle()));
  }

  void Invalidate() { plan_.Invalidate(); }

 private:
  void SaveIndices(const char* name) {
    auto tensor = input_.attr(name)();
    indices_.emplace_back(tensor, tensor.attr("clone")());
  }

  void Stale() {
    plan_.Invalidate();
    detail::RaiseSparseError({ValidationCode::kStaleStructure});
  }

  void CheckBinding(bool capture) {
    PythonSparseCall current;
    for (const auto& check : checks_)
      if (!check(current)) Stale();
    if (!version_) return;
    const auto now = input_.attr("_version").cast<std::uint64_t>();
    if (now == *version_) return;
    if (capture)
      detail::RaiseSparseError({ValidationCode::kStaleStructure},
                               "check changed indices outside capture");
    for (const auto& [index, snapshot] : indices_)
      if (!index.attr("equal")(snapshot).cast<bool>()) Stale();
    version_ = now;
  }

  PythonSparseCall owners_;
  std::vector<std::function<bool(PythonSparseCall&)>> checks_;
  py::object input_;
  std::optional<std::uint64_t> version_;
  std::vector<std::pair<py::object, py::object>> indices_;
  SparseFixedPlan plan_;
};

inline bool SparseReady(SparseFinalizeResult result) {
  CheckSparseResult(result.error);
  return result.state == SparseCompletion::kSuccess;
}

inline void BindSparseFixedPlan(py::module_& m) {
  if (py::hasattr(m, "SparseFixedPlan")) return;
  py::class_<PythonSparseSubmission>(m, "SparseSubmission")
      .def("query",
           [](const PythonSparseSubmission& s) {
             return SparseReady(s.done.Query());
           })
      .def("wait",
           [](const PythonSparseSubmission& s) {
             CheckSparseResult(s.done.Wait().error);
           })
      .def("wait_stream", [](const PythonSparseSubmission& s) {
        CheckSparseResult(s.done.WaitOn(s.owner->CurrentHandle()));
      });
  py::class_<PythonSparseFixedPlan, std::shared_ptr<PythonSparseFixedPlan>>(
      m, "SparseFixedPlan")
      .def_property_readonly(
          "can_capture",
          [](PythonSparseFixedPlan& p) { return p.plan().can_capture(); })
      .def("execute", &PythonSparseFixedPlan::Execute)
      .def("capture", &PythonSparseFixedPlan::Capture)
      .def("invalidate", &PythonSparseFixedPlan::Invalidate);
}
}  // namespace infini::ops

#endif  // INFINI_OPS_PYTHON_SPARSE_FIXED_PLAN_H_
