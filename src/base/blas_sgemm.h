#ifndef INFINI_OPS_BASE_BLAS_SGEMM_H_
#define INFINI_OPS_BASE_BLAS_SGEMM_H_

#include "operator.h"

namespace infini::ops::blas {

// Compute C = alpha * op(A) * op(B) + beta * C for FP32 matrices.
class Sgemm : public Operator<Sgemm> {
 public:
  Sgemm(const Tensor a, const Tensor b, float alpha, float beta, bool trans_a,
        bool trans_b, Tensor c) {}

  virtual void operator()(const Tensor a, const Tensor b, float alpha,
                          float beta, bool trans_a, bool trans_b,
                          Tensor c) const = 0;
};

}  // namespace infini::ops::blas

#endif
