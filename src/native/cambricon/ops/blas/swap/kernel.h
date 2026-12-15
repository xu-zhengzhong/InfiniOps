#ifndef INFINI_OPS_CAMBRICON_BLAS_SWAP_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SWAP_KERNEL_H_

#include "base/blas_swap.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Swap, Device::Type::kCambricon> : public blas::Swap {
 public:
  static bool supports(const Tensor& x, const Tensor& y) {
    return cambricon::blas::VectorPair(x, y);
  }

  Operator(Tensor x, Tensor y)
      : blas::Swap{x, y},
        x_{x},
        y_{y},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(Tensor x, Tensor y) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_, supports(x, y) && x_.Matches(x) && y_.Matches(y));
    if (!x.size(0)) return;
    cambricon::blas::LaunchSwap(queue, tasks_, static_cast<float*>(x.data()),
                                static_cast<float*>(y.data()), x.size(0),
                                x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout y_;

  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
