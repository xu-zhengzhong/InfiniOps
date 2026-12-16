#ifndef INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_

#include "base/blas_axpy.h"
#include "native/cuda/metax/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Axpy, Device::Type::kMetax, 0>
    : public blas::metax::Vector<blas::Axpy> {
 public:
  using blas::metax::Vector<blas::Axpy>::Vector;

  void operator()(const Tensor alpha, const Tensor x, Tensor y) const override {
    Submit(supports(alpha, x, y) && x_.Matches(x) && y_.Matches(y),
           "mcblasSaxpy", [&](mcblasHandle_t handle, int n) {
             return mcblasSaxpy(
                 handle, n, static_cast<const float*>(alpha.data()),
                 blas::metax::LowAddress(x), static_cast<int>(x_.inc),
                 blas::metax::LowAddress(y), static_cast<int>(y_.inc));
           });
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_
