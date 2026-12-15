#ifndef INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_CLUSTER_H_
#define INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_CLUSTER_H_

#include "native/cambricon/ops/blas/common/reduction.h"

namespace infini::ops::cambricon::blas {

// One `Union1` on `mtp_592`. Keep short inputs on one core.
inline constexpr unsigned kReductionCores = 4;

template <bool RetryNonfinite, typename Op, typename Output>
__mlu_global__ void ReduceKernel(Op op, std::size_t n, Output* out) {
  using Partial = decltype(op(0, n));
  __nram__ Output result;
  if (taskDim == 1) {
    result = op(0, n).Value();
  } else {
    // Contiguous ranges and ordered merging preserve first-index ties.
    __mlu_shared__ char shared[kReductionCores * sizeof(Partial)];
    __nram__ Partial parts[kReductionCores];
    if (!__is_mpu()) {
      const std::size_t width = n / kReductionCores;
      const std::size_t begin = width * taskId;
      const std::size_t end = taskId == kReductionCores - 1 ? n : begin + width;
      parts[0] = op(begin, end);
      __memcpy(shared + taskId * sizeof(Partial), parts, sizeof(Partial),
               NRAM2SRAM);
    }
    __sync_cluster();
    if (__is_mpu() || taskId != 0) return;
    __memcpy(parts, shared, sizeof(parts), SRAM2NRAM);
    for (unsigned i = 1; i < kReductionCores; ++i) parts[0].Merge(parts[i]);
    result = parts[0].Value();
    if constexpr (RetryNonfinite) {
      // A partial dot product can overflow before cancellation with another
      // range. Retry in logical order on this core to recover a finite sum.
      if (!(fabsf(result) < INFINITY)) result = op(0, n).Value();
    }
  }
  __memcpy(out, &result, sizeof(result), NRAM2GDRAM);
}

template <bool RetryNonfinite = false, typename Op, typename Output>
inline void LaunchReduction(cnrtQueue_t queue, Op op, std::size_t n,
                            Output* out) {
  const bool parallel = n >= kVectorBlock;
  const cnrtDim3_t dim{parallel ? kReductionCores : 1U, 1, 1};
  const auto type = parallel ? cnrtFuncTypeUnion1 : cnrtFuncTypeBlock;
  ReduceKernel<RetryNonfinite><<<dim, type, queue>>>(op, n, out);
}

}  // namespace infini::ops::cambricon::blas

#endif
