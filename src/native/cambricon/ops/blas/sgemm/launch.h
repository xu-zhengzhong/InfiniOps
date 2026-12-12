#ifndef INFINI_OPS_CAMBRICON_BLAS_SGEMM_LAUNCH_H_
#define INFINI_OPS_CAMBRICON_BLAS_SGEMM_LAUNCH_H_

#include <cnrt.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::cambricon::blas {

inline constexpr std::size_t kSgemmRows = 4;
inline constexpr std::size_t kSgemmCols = 64;

// All strides describe logical matrices after applying the transpose flags.
struct SgemmParams {
  std::size_t m, n, k;
  std::size_t a_row, a_col, b_row, b_col, c_row, c_col;
  float alpha, beta;
};

void LaunchSgemm(cnrtQueue_t queue, uint32_t tasks, const float* a,
                 const float* b, float* c, SgemmParams params);

}  // namespace infini::ops::cambricon::blas

#endif
