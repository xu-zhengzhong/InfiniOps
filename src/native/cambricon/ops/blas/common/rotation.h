#ifndef INFINI_OPS_CAMBRICON_BLAS_ROTATION_H_
#define INFINI_OPS_CAMBRICON_BLAS_ROTATION_H_

#include "native/cambricon/ops/blas/common/vector.h"

namespace infini::ops::cambricon::blas {

__mlu_device__ inline void Rotate(float* x, float* y, std::size_t n,
                                  std::size_t incx, std::size_t incy, float h11,
                                  float h12, float h21, float h22) {
  __nram__ float left[kVectorBlock], right[kVectorBlock];
  __nram__ float first[kVectorBlock], temp[kVectorBlock];
  for (std::size_t i = taskId * kVectorBlock; i < n;
       i += taskDim * kVectorBlock) {
    const auto count = TileCount(n - i);
    Load(left, x + i * incx, incx, count);
    Load(right, y + i * incy, incy, count);
    // Both rows of the transform use the original x and y.
    __bang_mul_scalar(first, left, h11, count);
    __bang_mul_scalar(temp, right, h12, count);
    __bang_add(first, first, temp, count);
    __bang_mul_scalar(left, left, h21, count);
    __bang_mul_scalar(right, right, h22, count);
    __bang_add(left, left, right, count);
    Store(x + i * incx, first, incx, count);
    Store(y + i * incy, left, incy, count);
  }
}

}  // namespace infini::ops::cambricon::blas

#endif
