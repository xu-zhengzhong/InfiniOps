#ifndef INFINI_OPS_BASE_BLAS_ROTM_H_
#define INFINI_OPS_BASE_BLAS_ROTM_H_

#include "operator.h"

namespace infini::ops::blas {

// Apply a modified rotation with device `param = [flag, h11, h21, h12, h22]`.
class Rotm : public Operator<Rotm> {
 public:
  Rotm(const Tensor param, Tensor x, Tensor y) {}

  virtual void operator()(const Tensor param, Tensor x, Tensor y) const = 0;
};

}  // namespace infini::ops::blas

#endif
