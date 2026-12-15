#ifndef INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_INDEX_H_
#define INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_INDEX_H_

#include <cstdint>

#include "native/cambricon/ops/blas/common/reduction_cluster.h"

namespace infini::ops::cambricon::blas {

template <bool FindMax>
struct IndexRange {
  const float* x;

  std::size_t incx;

  struct Partial {
    uint32_t best = 0;

    int32_t index = 0;

    __mlu_device__ bool IsNan() const { return best > 0x7f800000U; }

    __mlu_device__ void Merge(const Partial& other) {
      if (!IsNan() && (!index || other.IsNan() ||
                       (FindMax ? other.best > best : other.best < best))) {
        *this = other;
      }
    }

    __mlu_device__ int32_t Value() const { return index; }
  };

  __mlu_device__ Partial operator()(std::size_t begin, std::size_t end) const {
    __nram__ float values[kVectorBlock];
    Partial result;
    for (std::size_t start = begin; start < end; start += kVectorBlock) {
      const auto count = TileCount(end - start);
      LoadStrided(values, x + start * incx, incx, count);
      for (std::size_t i = 0; i < count; ++i) {
        // Magnitude bits preserve the order of subnormals even with FTZ.
        uint32_t bits;
        __builtin_memcpy(&bits, &values[i], sizeof(bits));
        result.Merge({bits & 0x7fffffffU, static_cast<int32_t>(start + i + 1)});
        if (result.IsNan()) return result;
      }
    }
    return result;
  }
};

}  // namespace infini::ops::cambricon::blas

#endif
