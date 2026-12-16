#ifndef INFINI_OPS_BASE_BLAS_AXPY_H_
#define INFINI_OPS_BASE_BLAS_AXPY_H_

#include "base/blas/vector.h"

namespace infini::ops::blas {

// Add `alpha * x` to `y` in place using a device scalar.
class Axpy : public Operator<Axpy> {
 public:
  Axpy(const Tensor alpha, const Tensor x, Tensor y) : x_{x}, y_{y} {
    (void)alpha;
  }

  virtual void operator()(const Tensor alpha, const Tensor x,
                          Tensor y) const = 0;

  static bool ValidOperands(const Tensor& alpha, const Tensor& x,
                            const Tensor& y) {
    return detail::ValidPair(x, y, &alpha);
  }

 protected:
  const detail::VectorLayout x_;

  const detail::VectorLayout y_;
};

}  // namespace infini::ops::blas

namespace infini::ops {

template <>
struct CacheKeyBuilder<blas::Axpy> : blas::detail::VectorCacheKey<blas::Axpy> {
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_BLAS_AXPY_H_
