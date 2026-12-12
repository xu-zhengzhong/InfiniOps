#ifndef INFINI_OPS_BASE_TO_DENSE_H_
#define INFINI_OPS_BASE_TO_DENSE_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Forward-only Tensor.to_dense with a caller-provided FP32 output.
class ToDense : public Operator<ToDense> {
 public:
  // Defer the public factory lookup until the installed operator
  // instantiations are visible to the caller.
  template <typename = void>
  static void Call(const SparseTensor& input, Tensor out) {
    Call(Handle{}, DefaultConfig(input.device().type()), input, out);
  }

  template <typename = void>
  static void Call(const Handle& handle, const Config& config,
                   const SparseTensor& input, Tensor out) {
    WithComponents(input, out, [&](const auto&... tensors) {
      Operator<ToDense>::Call(handle, config, tensors...);
    });
  }

  // Only the checked output carries the logical shape across dispatch. The
  // two arities keep COO and CSR distinct in the existing operator cache.
  template <class Dispatch>
  static void WithComponents(const SparseTensor& input, Tensor out,
                             Dispatch dispatch) {
    if (out.shape() != input.shape()) {
      throw std::invalid_argument("ToDense output shape must match the input");
    }
    if (const auto* coo = input.coo()) {
      dispatch(coo->indices, input.values(), out);
    } else {
      const auto& csr = *input.csr();
      dispatch(csr.crow_indices, csr.col_indices, input.values(), out);
    }
  }

  ToDense(const Tensor indices, const Tensor values, Tensor out)
      : backend_{values.device().type()} {}

  ToDense(const Tensor crow_indices, const Tensor col_indices,
          const Tensor values, Tensor out)
      : backend_{values.device().type()} {}

  static bool supports(const Tensor& indices, const Tensor& values,
                       const Tensor& out) {
    return ValidOutput(values, out) &&
           SparseTensor::Coo(indices, values, Tensor::Shape{out.shape()})
               .has_value();
  }

  static bool supports(const Tensor& crow_indices, const Tensor& col_indices,
                       const Tensor& values, const Tensor& out) {
    return ValidOutput(values, out) &&
           SparseTensor::Csr(crow_indices, col_indices, values,
                             Tensor::Shape{out.shape()})
               .has_value();
  }

  void operator()(const Tensor indices, const Tensor values, Tensor out) const {
    Execute(SparseTensor::Coo(indices, values, Tensor::Shape{out.shape()}),
            out);
  }

  void operator()(const Tensor crow_indices, const Tensor col_indices,
                  const Tensor values, Tensor out) const {
    Execute(SparseTensor::Csr(crow_indices, col_indices, values,
                              Tensor::Shape{out.shape()}),
            out);
  }

 private:
  virtual void Run(const SparseTensor& input, Tensor out) const = 0;

  static bool ValidOutput(const Tensor& values, const Tensor& out) {
    if (out.ndim() != 2 || out.strides().size() != 2 ||
        values.dtype() != DataType::kFloat32 || out.dtype() != values.dtype() ||
        out.device() != values.device()) {
      return false;
    }
    if (out.size(0) == 0 || out.size(1) == 0) return true;

    constexpr auto kMaxElements =
        std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
    return out.size(0) <= kMaxElements / out.size(1) &&
           (out.size(1) == 1 || out.stride(1) == 1) &&
           (out.size(0) == 1 ||
            out.stride(0) == static_cast<Tensor::Stride>(out.size(1)));
  }

  // SparseTensorView has already checked the nonnegative strides and span.
  static bool Overlaps(const Tensor& component, std::uintptr_t begin,
                       std::uintptr_t end) {
    if (component.numel() == 0) return false;
    std::size_t last = 0;
    for (std::size_t i = 0; i < component.ndim(); ++i) {
      last += (component.size(i) - 1) * component.stride(i);
    }
    const auto address = reinterpret_cast<std::uintptr_t>(component.data());
    return address < end &&
           begin < address + (last + 1) * component.element_size();
  }

  void Execute(const std::optional<SparseTensor>& input, Tensor out) const {
    // Pointers can change on a cache hit. Validate before clearing any output.
    if (!input || !ValidOutput(input->values(), out) ||
        input->device().type() != backend_) {
      throw std::invalid_argument("Invalid ToDense components or output");
    }
    if (out.numel() != 0) {
      const auto begin = reinterpret_cast<std::uintptr_t>(out.data());
      const auto bytes = out.numel() * sizeof(float);
      if (!begin || begin % alignof(float) != 0 ||
          bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::invalid_argument("Invalid ToDense output storage");
      }
      const auto overlaps = [&](const Tensor& t) {
        return Overlaps(t, begin, begin + bytes);
      };
      if (overlaps(input->values()) ||
          (input->coo() && overlaps(input->coo()->indices)) ||
          (input->csr() && (overlaps(input->csr()->crow_indices) ||
                            overlaps(input->csr()->col_indices)))) {
        throw std::invalid_argument("ToDense output overlaps sparse storage");
      }
    }
    Run(*input, out);
  }

  Device::Type backend_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_TO_DENSE_H_
