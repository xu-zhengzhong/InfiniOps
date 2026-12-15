#ifndef INFINI_OPS_CAMBRICON_BLAS_ROTATION_H_
#define INFINI_OPS_CAMBRICON_BLAS_ROTATION_H_

#include "native/cambricon/ops/blas/common/update.h"

namespace infini::ops::cambricon::blas {

__mlu_device__ inline void Rotate(float* x, float* y, std::size_t n,
                                  std::size_t incx, std::size_t incy, float h11,
                                  float h12, float h21, float h22) {
  __nram__ float left[kUpdateBlock], right[kUpdateBlock];
  __nram__ float first[kUpdateBlock], temp[kUpdateBlock];
  const auto block = UpdateTileSize(n);
  for (std::size_t i = taskId * block; i < n; i += taskDim * block) {
    const auto count = n - i < block ? n - i : block;
    ReadUpdate(left, x + i * incx, incx, count);
    ReadUpdate(right, y + i * incy, incy, count);
    // Both rows of the transform use the original `x` and `y`.
    __bang_mul_scalar(first, left, h11, count);
    __bang_mul_scalar(temp, right, h12, count);
    __bang_add(first, first, temp, count);
    __bang_mul_scalar(left, left, h21, count);
    __bang_mul_scalar(right, right, h22, count);
    __bang_add(left, left, right, count);
    WriteUpdate(x + i * incx, first, incx, count);
    WriteUpdate(y + i * incy, left, incy, count);
  }
}

}  // namespace infini::ops::cambricon::blas

#endif
