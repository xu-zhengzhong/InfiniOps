#ifndef INFINI_OPS_COMMON_OP_UTILS_SPBLAS_VECTOR_H_
#define INFINI_OPS_COMMON_OP_UTILS_SPBLAS_VECTOR_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "data_type.h"
#include "tensor.h"

#ifdef INFINI_OPS_HAS_SPARSE

namespace infini::ops::detail {

// The InfiniRT factory guarantees immutable, contiguous int32/FP32 components
// of the expected shape on the same device. Only `y` has independent metadata.
inline bool SupportsSpblasVector(const SparseTensor& x, const Tensor& y) {
  return x.layout() == SparseLayout::kCoo && y.device() == x.device() &&
         y.dtype() == DataType::kFloat32 && y.ndim() == 1 &&
         y.strides().size() == 1 && y.IsContiguous() &&
         y.size(0) == x.shape()[0] &&
         y.size(0) <= std::numeric_limits<std::int64_t>::max() &&
         y.size(0) <= std::numeric_limits<std::size_t>::max() / sizeof(float);
}

struct SpblasRange {
  std::uintptr_t start;

  std::size_t bytes;

  bool Valid(std::size_t alignment) const {
    return bytes == 0 ||
           (start != 0 && start % alignment == 0 &&
            bytes - 1 <= std::numeric_limits<std::uintptr_t>::max() - start);
  }

  bool Overlaps(SpblasRange other) const {
    if (bytes == 0 || other.bytes == 0) return false;
    return start <= other.start ? other.start - start < bytes
                                : start - other.start < other.bytes;
  }
};

enum class SpblasOutput { kValues, kDense };

inline bool ValidSpblasVector(const SparseTensor& x, const Tensor& y,
                              SpblasOutput output) {
  if (!SupportsSpblasVector(x, y)) return false;
  const SpblasRange indices{
      reinterpret_cast<std::uintptr_t>(x.indices()->data()),
      sizeof(std::int32_t) * x.nnz()};
  const SpblasRange values{reinterpret_cast<std::uintptr_t>(x.values().data()),
                           sizeof(float) * x.nnz()};
  const SpblasRange dense{reinterpret_cast<std::uintptr_t>(y.data()),
                          sizeof(float) * y.size(0)};
  const auto writable = output == SpblasOutput::kValues ? values : dense;
  return indices.Valid(alignof(std::int32_t)) && values.Valid(alignof(float)) &&
         dense.Valid(alignof(float)) && !values.Overlaps(dense) &&
         !writable.Overlaps(indices);
}

inline bool ValidSpblasGather(const Tensor& y, const SparseTensor& x) {
  return ValidSpblasVector(x, y, SpblasOutput::kValues);
}

inline bool ValidSpblasScatter(const SparseTensor& x, const Tensor& y) {
  return ValidSpblasVector(x, y, SpblasOutput::kDense);
}

inline void CheckSpblasInvocation(bool valid, const char* operation) {
  if (!valid) {
    std::fprintf(stderr, "Invalid `%s` metadata, storage or memory overlap.\n",
                 operation);
    std::abort();
  }
}

}  // namespace infini::ops::detail

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_COMMON_OP_UTILS_SPBLAS_VECTOR_H_
