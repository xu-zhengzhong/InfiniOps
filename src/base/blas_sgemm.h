#ifndef INFINI_OPS_BASE_BLAS_SGEMM_H_
#define INFINI_OPS_BASE_BLAS_SGEMM_H_

#include "operator.h"

namespace infini::ops::blas {

// Compute `c = alpha * op(a) * op(b) + beta * c` for FP32 matrices.
class Sgemm : public Operator<Sgemm> {
 public:
  Sgemm(const Tensor a, const Tensor b, bool trans_a, bool trans_b, float alpha,
        float beta, Tensor c) {}

  virtual void operator()(const Tensor a, const Tensor b, bool trans_a,
                          bool trans_b, float alpha, float beta,
                          Tensor c) const = 0;
};

}  // namespace infini::ops::blas

#endif
