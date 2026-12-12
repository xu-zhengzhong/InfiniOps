#ifndef INFINI_OPS_BASE_BLAS_NRM2_H_
#define INFINI_OPS_BASE_BLAS_NRM2_H_

#include "operator.h"

namespace infini::ops::blas {

// Write the Euclidean norm to a scalar FP32 device tensor.
class Nrm2 : public Operator<Nrm2> {
 public:
  Nrm2(const Tensor x, Tensor out) {}

  virtual void operator()(const Tensor x, Tensor out) const = 0;
};

}  // namespace infini::ops::blas

#endif
