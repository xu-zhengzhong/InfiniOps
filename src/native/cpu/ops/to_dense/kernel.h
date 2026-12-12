#ifndef INFINI_OPS_CPU_TO_DENSE_KERNEL_H_
#define INFINI_OPS_CPU_TO_DENSE_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "base/to_dense.h"

namespace infini::ops {

template <>
class Operator<ToDense, Device::Type::kCpu> : public ToDense {
 public:
  using ToDense::ToDense;

 private:
  void Run(const SparseTensor& input, Tensor out) const override {
    if (input.coo()) {
      ConvertCoo(input, out);
    } else if (input.csr()->crow_indices.dtype() == DataType::kInt32) {
      ConvertCsr<std::int32_t>(input, out);
    } else {
      ConvertCsr<std::int64_t>(input, out);
    }
  }

  static void ConvertCoo(const SparseTensor& input, Tensor out) {
    const auto& indices = input.coo()->indices;
    const auto* coords = static_cast<const std::int64_t*>(indices.data());
    const auto* values = static_cast<const float*>(input.values().data());
    auto* result = static_cast<float*>(out.data());

    for (std::size_t k = 0; k < input.nnz(); ++k) {
      const auto offset = k * indices.stride(1);
      const auto row = coords[offset];
      const auto col = coords[offset + indices.stride(0)];
      if (row < 0 || static_cast<std::size_t>(row) >= out.size(0) || col < 0 ||
          static_cast<std::size_t>(col) >= out.size(1)) {
        throw std::invalid_argument("ToDense COO coordinate is out of bounds");
      }
    }

    if (!out.numel()) return;
    std::fill_n(result, out.numel(), 0.0f);
    for (std::size_t k = 0; k < input.nnz(); ++k) {
      const auto offset = k * indices.stride(1);
      const auto row = coords[offset];
      const auto col = coords[offset + indices.stride(0)];
      result[row * out.size(1) + col] += values[k * input.values().stride(0)];
    }
  }

  template <typename Index>
  static void ConvertCsr(const SparseTensor& input, Tensor out) {
    const auto& csr = *input.csr();
    const auto* rows = static_cast<const Index*>(csr.crow_indices.data());
    const auto* columns = static_cast<const Index*>(csr.col_indices.data());
    const auto* values = static_cast<const float*>(input.values().data());
    auto* result = static_cast<float*>(out.data());
    const auto row_offset = [&](std::size_t i) {
      return rows[i * csr.crow_indices.stride(0)];
    };
    const auto column = [&](std::size_t k) {
      return columns[k * csr.col_indices.stride(0)];
    };

    if (row_offset(0) != 0 ||
        static_cast<std::size_t>(row_offset(out.size(0))) != input.nnz()) {
      throw std::invalid_argument(
          "ToDense CSR offsets must start at 0 and end at nnz");
    }
    for (std::size_t i = 0; i < out.size(0); ++i) {
      const auto begin = row_offset(i);
      const auto end = row_offset(i + 1);
      if (end < begin || static_cast<std::size_t>(end) > input.nnz()) {
        throw std::invalid_argument("Invalid ToDense CSR row offsets");
      }
      Index previous = -1;
      for (auto k = begin; k < end; ++k) {
        const auto col = column(k);
        if (col <= previous || static_cast<std::size_t>(col) >= out.size(1)) {
          throw std::invalid_argument("Invalid ToDense CSR column indices");
        }
        previous = col;
      }
    }

    if (!out.numel()) return;
    std::fill_n(result, out.numel(), 0.0f);
    for (std::size_t i = 0; i < out.size(0); ++i) {
      for (auto k = row_offset(i); k < row_offset(i + 1); ++k) {
        result[i * out.size(1) + column(k)] =
            values[k * input.values().stride(0)];
      }
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CPU_TO_DENSE_KERNEL_H_
