#ifndef INFINI_OPS_BASE_BLAS_ROTM_H_
#define INFINI_OPS_BASE_BLAS_ROTM_H_

#include "operator.h"

namespace infini::ops::blas {

// Modified plane rotation with device param = [flag, h11, h21, h12, h22].
class Rotm : public Operator<Rotm> {
 public:
  Rotm(Tensor x, Tensor y, const Tensor param) {}

  virtual void operator()(Tensor x, Tensor y, const Tensor param) const = 0;
};

}  // namespace infini::ops::blas

#endif
