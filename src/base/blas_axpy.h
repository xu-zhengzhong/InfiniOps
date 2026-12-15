#ifndef INFINI_OPS_BASE_BLAS_AXPY_H_
#define INFINI_OPS_BASE_BLAS_AXPY_H_

#include "operator.h"

namespace infini::ops::blas {

// Compute `y = alpha * x + y`. A zero `alpha` leaves `y` unchanged.
class Axpy : public Operator<Axpy> {
 public:
  Axpy(const Tensor x, float alpha, Tensor y) {}

  virtual void operator()(const Tensor x, float alpha, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
