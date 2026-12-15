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
  std::size_t m;

  std::size_t n;

  std::size_t k;

  std::size_t a_row;

  std::size_t a_col;

  std::size_t b_row;

  std::size_t b_col;

  std::size_t c_row;

  std::size_t c_col;

  float alpha;

  float beta;
};

void LaunchSgemm(cnrtQueue_t queue, uint32_t tasks, const float* a,
                 const float* b, float* c, SgemmParams params);

}  // namespace infini::ops::cambricon::blas

#endif
