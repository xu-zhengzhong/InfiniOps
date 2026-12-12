#ifndef INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_INDEX_H_
#define INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_INDEX_H_

#include <cstdint>

#include "native/cambricon/ops/blas/common/reduction.h"

namespace infini::ops::cambricon::blas {

template <bool FindMax>
__mlu_global__ void IndexKernel(const float* x, int32_t* out, std::size_t n,
                                std::size_t incx) {
  constexpr uint32_t kInfinity = 0x7f800000U;
  __nram__ float values[kVectorBlock];
  __nram__ int32_t result;
  result = 0;
  uint32_t best = 0;
  for (std::size_t start = 0; start < n; start += kVectorBlock) {
    const auto count = TileCount(n - start);
    Load(values, x + start * incx, incx, count);
    for (std::size_t i = 0; i < count; ++i) {
      // Magnitude bits preserve the order of subnormals even with FTZ.
      uint32_t bits;
      __builtin_memcpy(&bits, &values[i], sizeof(bits));
      const uint32_t magnitude = bits & 0x7fffffffU;
      const bool nan = magnitude > kInfinity;
      if (nan || !result || (FindMax ? magnitude > best : magnitude < best)) {
        result = static_cast<int32_t>(start + i + 1);
        best = magnitude;
      }
      if (nan) break;
    }
    if (best > kInfinity) break;
  }
  __memcpy(out, &result, sizeof(result), NRAM2GDRAM);
}

}  // namespace infini::ops::cambricon::blas

#endif
