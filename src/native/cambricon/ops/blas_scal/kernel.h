#ifndef INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_

#include "base/blas_scal.h"
#include "native/cambricon/ops/blas/vector.h"

namespace infini::ops::blas::cambricon {

void LaunchScal(cnrtDim3_t dim, cnrtQueue_t queue, std::size_t n,
                const float* alpha, float* x, std::int64_t incx);

}  // namespace infini::ops::blas::cambricon

namespace infini::ops {

template <>
class Operator<blas::Scal, Device::Type::kCambricon, 0>
    : public blas::cambricon::Vector<blas::Scal> {
 public:
  using blas::cambricon::Vector<blas::Scal>::Vector;

  void operator()(const Tensor alpha, Tensor x) const override {
    Submit(supports(alpha, x) && x_.Matches(x), "blas_scal",
           blas::cambricon::LaunchScal, static_cast<const float*>(alpha.data()),
           static_cast<float*>(x.data()), x_.inc);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_
