#ifndef INFINI_OPS_BASE_BLAS_SWAP_H_
#define INFINI_OPS_BASE_BLAS_SWAP_H_

#include "base/blas/vector.h"

namespace infini::ops::blas {

// Exchange the original values of `x` and `y`.
class Swap : public Operator<Swap> {
 public:
  Swap(Tensor x, Tensor y) : x_{x}, y_{y} {}

  virtual void operator()(Tensor x, Tensor y) const = 0;

  static bool ValidOperands(const Tensor& x, const Tensor& y) {
    return detail::ValidPair(x, y);
  }

 protected:
  const detail::VectorLayout x_;

  const detail::VectorLayout y_;
};

}  // namespace infini::ops::blas

namespace infini::ops {

template <>
struct CacheKeyBuilder<blas::Swap> : blas::detail::VectorCacheKey<blas::Swap> {
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_BLAS_SWAP_H_
