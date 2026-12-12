#ifndef INFINI_OPS_BASE_BLAS_IAMIN_H_
#define INFINI_OPS_BASE_BLAS_IAMIN_H_

#include "operator.h"

namespace infini::ops::blas {

// Write the first 1-based absolute minimum index, or 0 for an empty vector.
class Iamin : public Operator<Iamin> {
 public:
  Iamin(const Tensor x, Tensor out) {}

  virtual void operator()(const Tensor x, Tensor out) const = 0;
};

}  // namespace infini::ops::blas

#endif
