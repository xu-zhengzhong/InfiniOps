#ifndef INFINI_OPS_BASE_BLAS_GEMV_H_
#define INFINI_OPS_BASE_BLAS_GEMV_H_

#include "operator.h"

namespace infini::ops::blas {

// Compute `y = alpha * op(a) * x + beta * y` for a single FP32 matrix.
class Gemv : public Operator<Gemv> {
 public:
  Gemv(const Tensor a, const Tensor x, bool trans, float alpha, float beta,
       Tensor y) {}

  virtual void operator()(const Tensor a, const Tensor x, bool trans,
                          float alpha, float beta, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
