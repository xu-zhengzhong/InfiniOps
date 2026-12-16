#ifndef INFINI_OPS_CAMBRICON_BLAS_COPY_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_COPY_KERNEL_H_

#include "base/blas_copy.h"
#include "native/cambricon/ops/blas/vector.h"

namespace infini::ops::blas::cambricon {

void LaunchCopy(cnrtDim3_t dim, cnrtQueue_t queue, std::size_t n,
                const std::uint32_t* x, std::int64_t incx, std::uint32_t* y,
                std::int64_t incy);

}  // namespace infini::ops::blas::cambricon

namespace infini::ops {

template <>
class Operator<blas::Copy, Device::Type::kCambricon, 0>
    : public blas::cambricon::Vector<blas::Copy> {
 public:
  using blas::cambricon::Vector<blas::Copy>::Vector;

  void operator()(const Tensor x, Tensor y) const override {
    Submit(supports(x, y) && x_.Matches(x) && y_.Matches(y), "blas_copy",
           blas::cambricon::LaunchCopy,
           static_cast<const std::uint32_t*>(x.data()), x_.inc,
           static_cast<std::uint32_t*>(y.data()), y_.inc);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CAMBRICON_BLAS_COPY_KERNEL_H_
