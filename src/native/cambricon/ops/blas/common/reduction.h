#ifndef INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_H_
#define INFINI_OPS_CAMBRICON_BLAS_COMMON_REDUCTION_H_

#include <cmath>
#include <cstddef>

#include "native/cambricon/ops/blas/common/vector.h"

namespace infini::ops::cambricon::blas {

struct CompensatedSum {
  float sum = 0.0f;

  float correction = 0.0f;

  __mlu_device__ void Add(float term) {
    const float next = sum + term;
    // Neumaier summation retains small terms across cancellation. Skip the
    // correction for non-finite sums to avoid turning infinity into NaN.
    if (fabsf(next) < INFINITY) {
      correction +=
          fabsf(sum) >= fabsf(term) ? (sum - next) + term : (term - next) + sum;
    }
    sum = next;
  }

  __mlu_device__ void Merge(const CompensatedSum& other) {
    Add(other.sum);
    Add(other.correction);
  }

  __mlu_device__ float Value() const { return sum + correction; }
};

__mlu_device__ inline CompensatedSum DotSum(const float* x, const float* y,
                                            std::size_t n, std::size_t incx,
                                            std::size_t incy) {
  __nram__ float left[kVectorBlock], right[kVectorBlock];
  CompensatedSum total;
  for (std::size_t start = 0; start < n; start += kVectorBlock) {
    const auto count = TileCount(n - start);
    LoadStrided(left, x + start * incx, incx, count);
    LoadStrided(right, y + start * incy, incy, count);
    for (std::size_t i = 0; i < count; ++i) {
      total.Add(left[i] * right[i]);
    }
  }
  return total;
}

__mlu_device__ inline float Dot(const float* x, const float* y, std::size_t n,
                                std::size_t incx, std::size_t incy) {
  return DotSum(x, y, n, incx, incy).Value();
}

}  // namespace infini::ops::cambricon::blas

#endif
