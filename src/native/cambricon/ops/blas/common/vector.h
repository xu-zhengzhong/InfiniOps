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

}  // namespace infini::ops::cambricon::blas

#endif
