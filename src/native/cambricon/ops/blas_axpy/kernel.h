#ifndef INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_

#include "base/blas_axpy.h"
#include "native/cambricon/ops/blas/vector.h"

namespace infini::ops::blas::cambricon {

void LaunchAxpy(cnrtDim3_t dim, cnrtQueue_t queue, std::size_t n,
                const float* alpha, const float* x, std::int64_t incx, float* y,
                std::int64_t incy);

}  // namespace infini::ops::blas::cambricon

namespace infini::ops {

template <>
class Operator<blas::Axpy, Device::Type::kCambricon, 0>
    : public blas::cambricon::Vector<blas::Axpy> {
 public:
  using blas::cambricon::Vector<blas::Axpy>::Vector;

  void operator()(const Tensor alpha, const Tensor x, Tensor y) const override {
    Submit(supports(alpha, x, y) && x_.Matches(x) && y_.Matches(y), "blas_axpy",
           blas::cambricon::LaunchAxpy, static_cast<const float*>(alpha.data()),
           static_cast<const float*>(x.data()), x_.inc,
           static_cast<float*>(y.data()), y_.inc);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_
