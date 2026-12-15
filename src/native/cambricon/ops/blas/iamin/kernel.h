#ifndef INFINI_OPS_CAMBRICON_BLAS_IAMIN_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_IAMIN_KERNEL_H_

#include "base/blas_iamin.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Iamin, Device::Type::kCambricon> : public blas::Iamin {
 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    return cambricon::blas::ValidView(x, 1) &&
           cambricon::blas::ValidView(out, 0, DataType::kInt32) &&
           x.device() == out.device() && cambricon::blas::Disjoint(x, out) &&
           x.size(0) <= INT32_MAX;
  }

  Operator(const Tensor x, Tensor out)
      : blas::Iamin{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_,
        supports(x, out) && x_.Matches(x) && out_.Matches(out));

    cambricon::blas::LaunchIamin(queue, static_cast<const float*>(x.data()),
                                 static_cast<int32_t*>(out.data()), x.size(0),
                                 x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout out_;
};

}  // namespace infini::ops

#endif
