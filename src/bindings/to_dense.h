#ifndef INFINI_OPS_BINDINGS_TO_DENSE_H_
#define INFINI_OPS_BINDINGS_TO_DENSE_H_

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "base/to_dense.h"
#include "generated/bindings/generated_dispatch.h"
#include "pybind11_utils.h"

namespace infini::ops {
namespace {

void SparseToDense(py::object input, py::object out, std::uintptr_t stream,
                   std::optional<std::size_t> implementation_index) {
  [[maybe_unused]] HostRangeScope scope{HostRangeLayer::kBindingBody};
  const auto torch = py::module_::import("torch");
  const auto layout = input.attr("layout");
  const bool coo = layout.is(torch.attr("sparse_coo"));
  if (!coo && !layout.is(torch.attr("sparse_csr"))) {
    throw py::value_error("ToDense requires a sparse COO or CSR tensor");
  }
  if (!out.attr("layout").is(torch.attr("strided")) ||
      !input.attr("dtype").is(torch.attr("float32")) ||
      !out.attr("dtype").is(torch.attr("float32"))) {
    throw py::value_error(
        "ToDense requires FP32 input and strided FP32 output");
  }

  // The dense descriptor cannot encode PyTorch's lazy negation bit.
  if (out.attr("is_neg")().cast<bool>()) {
    throw py::value_error("ToDense cannot write to a lazy negative view");
  }

  const auto shape =
      detail::VectorFromPybind11Handle<Tensor::Shape>(input.attr("shape"));
  const bool coalesced = coo && input.attr("is_coalesced")().cast<bool>();
  // Public COO accessors require coalesced storage. Keep the original
  // components alive through dispatch without sorting or copying them.
  const auto values = input.attr(coo && !coalesced ? "_values" : "values")();
  const auto indices =
      input.attr(coo ? (coalesced ? "indices" : "_indices") : "crow_indices")();
  const auto columns = coo ? py::none() : input.attr("col_indices")();
  const auto index_view = TensorFromPybind11Handle(indices);
  const auto value_view = TensorFromPybind11Handle(values);
  const auto sparse =
      coo ? SparseTensor::Coo(index_view, value_view, shape, coalesced)
          : SparseTensor::Csr(index_view, TensorFromPybind11Handle(columns),
                              value_view, shape);
  if (!sparse) {
    throw py::value_error(
        "ToDense requires a valid two-dimensional sparse matrix with scalar "
        "values");
  }

  Handle handle;
  handle.set_stream(reinterpret_cast<void*>(stream));
  Config config;
  if (implementation_index) {
    config.set_implementation_index(*implementation_index);
  } else if (!TuningManager::Instance().IsEnabled()) {
    config = ToDense::DefaultConfig(sparse->device().type());
  }
  ToDense::WithComponents(
      *sparse, TensorFromPybind11Handle(out), [&](const auto&... tensors) {
        generated_dispatch::CallToDense(handle, config, tensors...);
      });
}

}  // namespace

void BindToDense(py::module& m) {
  py::class_<ToDense>(m, "ToDense")
      .def_static(
          "active_implementation_indices",
          [](const std::string& device) {
            const auto type = TryDeviceTypeFromString<ToDense>(device);
            if (!type) return std::vector<std::size_t>{};
            return generated_dispatch::ActiveImplementationIndicesForToDense(
                *type);
          })
      .def_static("clear_cache", &generated_dispatch::ClearCacheForToDense);
  m.def("to_dense", &SparseToDense, py::arg("input"), py::arg("out"),
        py::kw_only(), py::arg("stream") = 0,
        py::arg("implementation_index") = py::none());
}

}  // namespace infini::ops

#endif  // INFINI_OPS_BINDINGS_TO_DENSE_H_
