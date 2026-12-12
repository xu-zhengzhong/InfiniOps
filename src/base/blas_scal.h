#ifndef INFINI_OPS_BASE_BLAS_SCAL_H_
#define INFINI_OPS_BASE_BLAS_SCAL_H_

#include "operator.h"

namespace infini::ops::blas {

// Scale the FP32 vector x in place.
class Scal : public Operator<Scal> {
 public:
  Scal(Tensor x, float alpha) {}

  virtual void operator()(Tensor x, float alpha) const = 0;
};

}  // namespace infini::ops::blas

#endif
