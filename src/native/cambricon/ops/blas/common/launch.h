#ifndef INFINI_OPS_CAMBRICON_BLAS_LAUNCH_H_
#define INFINI_OPS_CAMBRICON_BLAS_LAUNCH_H_

#include <cnrt.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::cambricon::blas {

// 4 KiB per FP32 tile, including short vectors with a partial final tile.
inline constexpr std::size_t kVectorBlock = 1024;

void LaunchAxpy(cnrtQueue_t queue, uint32_t tasks, const float* x, float alpha,
                float* y, std::size_t n, std::size_t incx, std::size_t incy);
void LaunchScal(cnrtQueue_t queue, uint32_t tasks, float* x, float alpha,
                std::size_t n, std::size_t incx);
void LaunchCopy(cnrtQueue_t queue, uint32_t tasks, const float* x, float* y,
                std::size_t n, std::size_t incx, std::size_t incy);
void LaunchSwap(cnrtQueue_t queue, uint32_t tasks, float* x, float* y,
                std::size_t n, std::size_t incx, std::size_t incy);

void LaunchRot(cnrtQueue_t queue, uint32_t tasks, float* x, float* y, float c,
               float s, std::size_t n, std::size_t incx, std::size_t incy);
void LaunchRotm(cnrtQueue_t queue, uint32_t tasks, float* x, float* y,
                const float* param, std::size_t n, std::size_t incx,
                std::size_t incy);

void LaunchDot(cnrtQueue_t queue, const float* x, const float* y, float* out,
               std::size_t n, std::size_t incx, std::size_t incy);
void LaunchAsum(cnrtQueue_t queue, const float* x, float* out, std::size_t n,
                std::size_t incx);
void LaunchNrm2(cnrtQueue_t queue, const float* x, float* out, std::size_t n,
                std::size_t incx);

void LaunchIamax(cnrtQueue_t queue, const float* x, int32_t* out, std::size_t n,
                 std::size_t incx);
void LaunchIamin(cnrtQueue_t queue, const float* x, int32_t* out, std::size_t n,
                 std::size_t incx);

}  // namespace infini::ops::cambricon::blas

#endif
