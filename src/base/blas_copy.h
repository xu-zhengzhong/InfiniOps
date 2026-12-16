#ifndef INFINI_OPS_BASE_BLAS_COPY_H_
#define INFINI_OPS_BASE_BLAS_COPY_H_

#include "base/blas/vector.h"

namespace infini::ops::blas {

// Copy `x` into `y`.
class Copy : public Operator<Copy> {
 public:
  Copy(const Tensor x, Tensor y) : x_{x}, y_{y} {}

  virtual void operator()(const Tensor x, Tensor y) const = 0;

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
struct CacheKeyBuilder<blas::Copy> : blas::detail::VectorCacheKey<blas::Copy> {
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_BLAS_COPY_H_
