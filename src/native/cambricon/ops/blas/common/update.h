#ifndef INFINI_OPS_CAMBRICON_BLAS_UPDATE_H_
#define INFINI_OPS_CAMBRICON_BLAS_UPDATE_H_

#include "native/cambricon/ops/blas/common/vector.h"

namespace infini::ops::cambricon::blas {

// ROT has the largest footprint: four FP32 tiles use 128 KiB of NRAM.
inline constexpr std::size_t kUpdateBlock = 8192;

__mlu_device__ inline std::size_t UpdateTileSize(std::size_t n) {
  // Round each task's share up to whole 4 KiB blocks, capped by NRAM.
  const auto wave = taskDim * kVectorBlock;
  if (n <= wave) return kVectorBlock;
  if (n >= taskDim * kUpdateBlock) return kUpdateBlock;
  return ((n + wave - 1) / wave) * kVectorBlock;
}

// Keep DMA checks and scalar fallback out of the contiguous inner loop.
// Inlining both paths increases short-vector latency on mtp_592.
__mlu_device__ static __attribute__((noinline)) void ReadUpdateStrided(
    float* dst, const float* src, std::size_t inc, std::size_t count) {
  LoadStrided(dst, src, inc, count);
}

__mlu_device__ static __attribute__((noinline)) void WriteUpdateStrided(
    float* dst, const float* src, std::size_t inc, std::size_t count) {
  StoreStrided(dst, src, inc, count);
}

__mlu_device__ inline void ReadUpdate(float* dst, const float* src,
                                      std::size_t inc, std::size_t count) {
  if (inc == 1 || count == 1) {
    Load(dst, src, 1, count);
  } else {
    ReadUpdateStrided(dst, src, inc, count);
  }
}

__mlu_device__ inline void WriteUpdate(float* dst, const float* src,
                                       std::size_t inc, std::size_t count) {
  if (inc == 1 || count == 1) {
    Store(dst, src, 1, count);
  } else {
    WriteUpdateStrided(dst, src, inc, count);
  }
}

}  // namespace infini::ops::cambricon::blas

#endif
