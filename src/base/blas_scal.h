#ifndef INFINI_OPS_BASE_BLAS_SCAL_H_
#define INFINI_OPS_BASE_BLAS_SCAL_H_

#include "base/blas/vector.h"

namespace infini::ops::blas {

// Scale a positive-stride vector in place by a device scalar.
class Scal : public Operator<Scal> {
 public:
  Scal(const Tensor alpha, Tensor x) : x_{x} { (void)alpha; }

  virtual void operator()(const Tensor alpha, Tensor x) const = 0;

  static bool ValidOperands(const Tensor& alpha, const Tensor& x) {
    detail::Span xs;
    return detail::VectorSpan(x, xs) && x.stride(0) > 0 &&
           detail::ValidAlpha(alpha, x, xs);
  }

 protected:
  const detail::VectorLayout x_;
};

}  // namespace infini::ops::blas

namespace infini::ops {

template <>
struct CacheKeyBuilder<blas::Scal> : blas::detail::VectorCacheKey<blas::Scal> {
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_BLAS_SCAL_H_
