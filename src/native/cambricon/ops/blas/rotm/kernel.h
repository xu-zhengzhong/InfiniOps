#ifndef INFINI_OPS_CAMBRICON_BLAS_ROTM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_ROTM_KERNEL_H_

#include "base/blas_rotm.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Rotm, Device::Type::kCambricon> : public blas::Rotm {
 public:
  static bool supports(const Tensor& param, const Tensor& x, const Tensor& y) {
    return cambricon::blas::VectorPair(x, y) &&
           cambricon::blas::ValidView(param, 1) &&
           param.device() == x.device() && param.size(0) == 5 &&
           param.stride(0) == 1 && cambricon::blas::Disjoint(param, x) &&
           cambricon::blas::Disjoint(param, y);
  }

  Operator(const Tensor param, Tensor x, Tensor y)
      : blas::Rotm{param, x, y},
        x_{x},
        y_{y},
        param_{param},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(const Tensor param, Tensor x, Tensor y) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_,
        supports(param, x, y) && x_.Matches(x) && y_.Matches(y) &&
            param_.Matches(param));
    if (!x.size(0)) return;
    cambricon::blas::LaunchRotm(queue, tasks_, static_cast<float*>(x.data()),
                                static_cast<float*>(y.data()),
                                static_cast<const float*>(param.data()),
                                x.size(0), x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout y_;

  cambricon::blas::Layout param_;

  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
