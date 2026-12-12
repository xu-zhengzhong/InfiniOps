#ifndef INFINI_OPS_BASE_BLAS_COPY_H_
#define INFINI_OPS_BASE_BLAS_COPY_H_

#include "operator.h"

namespace infini::ops::blas {

// Copy an equal-length FP32 vector without broadcasting or conversion.
class Copy : public Operator<Copy> {
 public:
  Copy(const Tensor x, Tensor y) {}

  virtual void operator()(const Tensor x, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
