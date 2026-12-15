#ifndef INFINI_OPS_CAMBRICON_BLAS_NRM2_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_NRM2_KERNEL_H_

#include "base/blas_nrm2.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Nrm2, Device::Type::kCambricon> : public blas::Nrm2 {
 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    return cambricon::blas::ValidView(x, 1) &&
           cambricon::blas::ValidView(out, 0) && x.device() == out.device() &&
           cambricon::blas::Disjoint(x, out);
  }

  Operator(const Tensor x, Tensor out) : blas::Nrm2{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_,
        supports(x, out) && x_.Matches(x) && out_.Matches(out));

    cambricon::blas::LaunchNrm2(queue, static_cast<const float*>(x.data()),
                                static_cast<float*>(out.data()), x.size(0),
                                x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout out_;
};

}  // namespace infini::ops

#endif
