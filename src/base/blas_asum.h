#ifndef INFINI_OPS_BASE_BLAS_ASUM_H_
#define INFINI_OPS_BASE_BLAS_ASUM_H_

#include "operator.h"

namespace infini::ops::blas {

// Write the sum of absolute values to a scalar FP32 device tensor.
class Asum : public Operator<Asum> {
 public:
  Asum(const Tensor x, Tensor out) {}

  virtual void operator()(const Tensor x, Tensor out) const = 0;
};

}  // namespace infini::ops::blas

#endif
