#ifndef INFINI_OPS_SPARSE_PYBIND_H_
#define INFINI_OPS_SPARSE_PYBIND_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "common/op_utils/spblas_vector.h"
#include "pybind11_utils.h"

namespace infini::ops {

// A lazy sign bit is invisible to a raw storage pointer. Do not materialize a
// temporary here: writes must reach the caller's original storage.
inline Tensor SparseOperandFromPybind11Handle(py::handle obj) {
  if (py::hasattr(obj, "is_neg") && obj.attr("is_neg")().cast<bool>()) {
    throw py::value_error(
        "Sparse operators do not support lazy negative views.");
  }
  return TensorFromPybind11Handle(obj);
}

namespace detail {

// Keep the Python tensors, not a snapshot of their storage addresses. A
// component may have been resized or rebound since the factory call.
struct PythonSparseTensor {
  py::object indices;

  py::object crow_indices;

  py::object col_indices;

  py::object values;

  Tensor::Shape shape;

  SparseTensor View() const {
    const auto data = SparseOperandFromPybind11Handle(values);
    const auto view =
        indices.is_none()
            ? SparseTensor::Csr(SparseOperandFromPybind11Handle(crow_indices),
                                SparseOperandFromPybind11Handle(col_indices),
                                data, shape)
            : SparseTensor::Coo(SparseOperandFromPybind11Handle(indices), data,
                                shape);
    if (!view) {
      throw py::value_error("Invalid sparse tensor component metadata.");
    }
    return *view;
  }
};

}  // namespace detail

inline SparseTensor SparseTensorFromPybind11Handle(py::handle obj) {
  if (!py::isinstance<detail::PythonSparseTensor>(obj)) {
    throw py::type_error("Expected an `infini.ops.SparseTensor`.");
  }
  return obj.cast<const detail::PythonSparseTensor&>().View();
}

inline std::uintptr_t CurrentSparseStream(const Device& device) {
  if (device.type() == Device::Type::kCpu) return 0;
  const bool mlu = device.type() == Device::Type::kCambricon;
  const py::object backend =
      py::module_::import("torch").attr(mlu ? "mlu" : "cuda");
  return backend.attr("current_stream")(device.index())
      .attr(mlu ? "mlu_stream" : "cuda_stream")
      .cast<std::uintptr_t>();
}

inline void ValidateSparseCall(const Tensor& y, const SparseTensor& x) {
  if (!detail::ValidSpblasGather(y, x)) {
    throw py::value_error("Invalid Gather metadata, storage or overlap.");
  }
}

inline void ValidateSparseCall(const SparseTensor& x, const Tensor& y) {
  if (!detail::ValidSpblasScatter(x, y)) {
    throw py::value_error("Invalid Scatter metadata, storage or overlap.");
  }
}

template <typename Op, typename... Args>
void ValidateSparseInstance(const Op& op, const Args&... args) {
  ValidateSparseCall(args...);
  if (!op.matches(args...)) {
    throw py::value_error("The arguments do not match the prepared operator.");
  }
}

inline void BindSparseTensor(py::module_& m) {
  using Sparse = detail::PythonSparseTensor;
  py::enum_<SparseLayout>(m, "SparseLayout")
      .value("kCoo", SparseLayout::kCoo)
      .value("kCsr", SparseLayout::kCsr);

  py::class_<Sparse>(m, "SparseTensor")
      .def_readonly("indices", &Sparse::indices)
      .def_readonly("crow_indices", &Sparse::crow_indices)
      .def_readonly("col_indices", &Sparse::col_indices)
      .def_readonly("values", &Sparse::values)
      .def_property_readonly(
          "device",
          [](const Sparse& x) { return py::getattr(x.values, "device"); })
      .def_property_readonly(
          "dtype",
          [](const Sparse& x) { return py::getattr(x.values, "dtype"); })
      .def_property_readonly("layout",
                             [](const Sparse& x) {
                               return x.indices.is_none() ? SparseLayout::kCsr
                                                          : SparseLayout::kCoo;
                             })
      .def_property_readonly("shape",
                             [](const Sparse& x) {
                               py::tuple shape(x.shape.size());
                               for (std::size_t i = 0; i < x.shape.size(); ++i)
                                 shape[i] = x.shape[i];
                               return shape;
                             })
      .def_property_readonly("ndim",
                             [](const Sparse& x) { return x.shape.size(); })
      .def_property_readonly("nnz",
                             [](const Sparse& x) { return x.View().nnz(); });

  m.def(
      "sparse_coo_tensor",
      [](py::object indices, py::object values, py::handle size) {
        Sparse result{std::move(indices), py::none(), py::none(),
                      std::move(values),
                      detail::VectorFromPybind11Handle<Tensor::Shape>(size)};
        result.View();
        return result;
      },
      py::arg("indices").none(false), py::arg("values").none(false),
      py::arg("size"));

  m.def(
      "sparse_csr_tensor",
      [](py::object crow_indices, py::object col_indices, py::object values,
         py::handle size) {
        Sparse result{py::none(), std::move(crow_indices),
                      std::move(col_indices), std::move(values),
                      detail::VectorFromPybind11Handle<Tensor::Shape>(size)};
        result.View();
        return result;
      },
      py::arg("crow_indices").none(false), py::arg("col_indices").none(false),
      py::arg("values").none(false), py::arg("size"));

  m.def(
      "check_sparse_tensor_invariants",
      [](const Sparse& x, std::optional<std::uintptr_t> stream) {
        const auto view = x.View();
        const auto raw = stream ? *stream : CurrentSparseStream(view.device());
        return CheckSparseTensorInvariants(view, reinterpret_cast<void*>(raw));
      },
      py::arg("tensor"), py::kw_only(), py::arg("stream") = py::none());
}

}  // namespace infini::ops

#endif  // INFINI_OPS_SPARSE_PYBIND_H_
