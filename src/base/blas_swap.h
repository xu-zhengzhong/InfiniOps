#ifndef INFINI_OPS_BASE_BLAS_SWAP_H_
#define INFINI_OPS_BASE_BLAS_SWAP_H_

#include "operator.h"

namespace infini::ops::blas {

// Exchange two equal-length, non-overlapping FP32 vectors.
class Swap : public Operator<Swap> {
 public:
  Swap(Tensor x, Tensor y) {}

  virtual void operator()(Tensor x, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
