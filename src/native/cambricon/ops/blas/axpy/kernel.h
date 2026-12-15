#ifndef INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_

#include "base/blas_axpy.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Axpy, Device::Type::kCambricon> : public blas::Axpy {
 public:
  static bool supports(const Tensor& x, float, const Tensor& y) {
    return cambricon::blas::VectorPair(x, y);
  }

  Operator(const Tensor x, float alpha, Tensor y)
      : blas::Axpy{x, alpha, y},
        x_{x},
        y_{y},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(const Tensor x, float alpha, Tensor y) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_,
        supports(x, alpha, y) && x_.Matches(x) && y_.Matches(y));
    if (!x.size(0) || alpha == 0.0f) return;
    cambricon::blas::LaunchAxpy(
        queue, tasks_, static_cast<const float*>(x.data()), alpha,
        static_cast<float*>(y.data()), x.size(0), x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  cambricon::blas::Layout y_;

  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
