#ifndef INFINI_OPS_BASE_BLAS_IAMAX_H_
#define INFINI_OPS_BASE_BLAS_IAMAX_H_

#include "operator.h"

namespace infini::ops::blas {

// Write the first 1-based absolute maximum index, or 0 for an empty vector.
class Iamax : public Operator<Iamax> {
 public:
  Iamax(const Tensor x, Tensor out) {}

  virtual void operator()(const Tensor x, Tensor out) const = 0;
};

}  // namespace infini::ops::blas

#endif
