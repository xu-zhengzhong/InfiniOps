#ifndef INFINI_OPS_CAMBRICON_BLAS_VECTOR_H_
#define INFINI_OPS_CAMBRICON_BLAS_VECTOR_H_

#include <bang.h>

#include <cstddef>

#include "native/cambricon/ops/blas/common/launch.h"

namespace infini::ops::cambricon::blas {

__mlu_device__ inline std::size_t TileCount(std::size_t remaining) {
  return remaining < kVectorBlock ? remaining : kVectorBlock;
}

__mlu_device__ inline void Load(float* dst, const float* src, std::size_t inc,
                                std::size_t count) {
  if (inc == 1) {
    __memcpy(dst, src, count * sizeof(float), GDRAM2NRAM);
  } else {
    for (std::size_t i = 0; i < count; ++i) dst[i] = src[i * inc];
  }
}

__mlu_device__ inline void Store(float* dst, const float* src, std::size_t inc,
                                 std::size_t count) {
  if (inc == 1) {
    __memcpy(dst, src, count * sizeof(float), NRAM2GDRAM);
  } else {
    for (std::size_t i = 0; i < count; ++i) dst[i * inc] = src[i];
  }
}

// The view contract guarantees `float` alignment. In a 2D copy each row is
// one `float`, with a signed 32-bit source byte stride and 16-bit repeat count.
__mlu_device__ inline bool CanUseStridedCopy(std::size_t inc,
                                             std::size_t count) {
  return inc > 1 && inc <= INT32_MAX / sizeof(float) && count > 1 &&
         count - 1 <= UINT16_MAX;
}

__mlu_device__ inline void LoadStrided(float* dst, const float* src,
                                       std::size_t inc, std::size_t count) {
  if (inc == 1) {
    Load(dst, src, 1, count);
  } else if (CanUseStridedCopy(inc, count)) {
    __memcpy(dst, src, sizeof(float), GDRAM2NRAM, sizeof(float),
             inc * sizeof(float), count - 1);
  } else {
    Load(dst, src, inc, count);
  }
}

__mlu_device__ inline void StoreStrided(float* dst, const float* src,
                                        std::size_t inc, std::size_t count) {
  if (inc == 1) {
    Store(dst, src, 1, count);
  } else if (CanUseStridedCopy(inc, count)) {
    __memcpy(dst, src, sizeof(float), NRAM2GDRAM, inc * sizeof(float),
             sizeof(float), count - 1);
  } else {
    Store(dst, src, inc, count);
  }
}

}  // namespace infini::ops::cambricon::blas

#endif
