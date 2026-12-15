#ifndef INFINI_OPS_CAMBRICON_BLAS_DOT_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_DOT_KERNEL_H_

#include "base/blas_dot.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Dot, Device::Type::kCambricon> : public blas::Dot {
 public:
  static bool supports(const Tensor& x, const Tensor& y, const Tensor& out) {
    return cambricon::blas::ValidView(x, 1) &&
           cambricon::blas::ValidView(out, 0) && x.device() == out.device() &&
           cambricon::blas::Disjoint(x, out) &&
           cambricon::blas::ValidView(y, 1) && x.device() == y.device() &&
           x.size(0) == y.size(0) && cambricon::blas::Disjoint(y, out);
  }

  Operator(const Tensor x, const Tensor y, Tensor out)
      : blas::Dot{x, y, out}, x_{x}, y_{y}, out_{out} {}

  void operator()(const Tensor x, const Tensor y, Tensor out) const override {
    const auto queue =
        cambricon::blas::CheckedQueue(x.device(), stream_,
                                      supports(x, y, out) && x_.Matches(x) &&
                                          y_.Matches(y) && out_.Matches(out));

    cambricon::blas::LaunchDot(queue, static_cast<const float*>(x.data()),
                               static_cast<const float*>(y.data()),
                               static_cast<float*>(out.data()), x.size(0),
                               x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout y_;

  cambricon::blas::Layout out_;
};

}  // namespace infini::ops

#endif
