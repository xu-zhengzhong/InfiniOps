#ifndef INFINI_OPS_BASE_BLAS_DOT_H_
#define INFINI_OPS_BASE_BLAS_DOT_H_

#include "operator.h"

namespace infini::ops::blas {

// Write the FP32 inner product to a scalar device tensor.
class Dot : public Operator<Dot> {
 public:
  Dot(const Tensor x, const Tensor y, Tensor out) {}

  virtual void operator()(const Tensor x, const Tensor y, Tensor out) const = 0;
};

}  // namespace infini::ops::blas

#endif
