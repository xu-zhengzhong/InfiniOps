#ifndef INFINI_OPS_BASE_BLAS_GER_H_
#define INFINI_OPS_BASE_BLAS_GER_H_

#include "operator.h"

namespace infini::ops::blas {

// Update the FP32 matrix `a` in place by adding `alpha * x * transpose(y)`.
class Ger : public Operator<Ger> {
 public:
  Ger(const Tensor x, const Tensor y, float alpha, Tensor a) {}

  virtual void operator()(const Tensor x, const Tensor y, float alpha,
                          Tensor a) const = 0;
};

}  // namespace infini::ops::blas

#endif
