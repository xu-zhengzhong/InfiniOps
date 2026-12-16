#ifndef INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_

#include "base/blas_scal.h"
#include "native/cuda/metax/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Scal, Device::Type::kMetax, 0>
    : public blas::metax::Vector<blas::Scal> {
 public:
  using blas::metax::Vector<blas::Scal>::Vector;

  void operator()(const Tensor alpha, Tensor x) const override {
    Submit(supports(alpha, x) && x_.Matches(x), "mcblasSscal",
           [&](mcblasHandle_t handle, int n) {
             return mcblasSscal(
                 handle, n, static_cast<const float*>(alpha.data()),
                 blas::metax::LowAddress(x), static_cast<int>(x_.inc));
           });
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_
