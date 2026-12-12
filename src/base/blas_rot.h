#ifndef INFINI_OPS_BASE_BLAS_ROT_H_
#define INFINI_OPS_BASE_BLAS_ROT_H_

#include "operator.h"

namespace infini::ops::blas {

// Rotate in place using (c*x + s*y, c*y - s*x) from the original pair.
class Rot : public Operator<Rot> {
 public:
  Rot(Tensor x, Tensor y, float c, float s) {}

  virtual void operator()(Tensor x, Tensor y, float c, float s) const = 0;
};

}  // namespace infini::ops::blas

#endif
