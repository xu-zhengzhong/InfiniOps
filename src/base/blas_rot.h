#ifndef INFINI_OPS_BASE_BLAS_ROT_H_
#define INFINI_OPS_BASE_BLAS_ROT_H_

#include "operator.h"

namespace infini::ops::blas {

// Rotate in place using `(c*x + s*y, c*y - s*x)` from the original pair.
class Rot : public Operator<Rot> {
 public:
  Rot(float c, float s, Tensor x, Tensor y) {}

  virtual void operator()(float c, float s, Tensor x, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
