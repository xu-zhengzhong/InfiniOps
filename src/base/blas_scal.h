#ifndef INFINI_OPS_BASE_BLAS_SCAL_H_
#define INFINI_OPS_BASE_BLAS_SCAL_H_

#include "operator.h"

namespace infini::ops::blas {

// Scale the FP32 vector `x` in place.
class Scal : public Operator<Scal> {
 public:
  Scal(float alpha, Tensor x) {}

  virtual void operator()(float alpha, Tensor x) const = 0;
};

}  // namespace infini::ops::blas

#endif
