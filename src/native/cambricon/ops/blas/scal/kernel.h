#ifndef INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_

#include "base/blas_scal.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Scal, Device::Type::kCambricon> : public blas::Scal {
 public:
  static bool supports(float, const Tensor& x) {
    return cambricon::blas::ValidView(x, 1);
  }

  Operator(float alpha, Tensor x)
      : blas::Scal{alpha, x}, x_{x}, tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(float alpha, Tensor x) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        x.device(), stream_, supports(alpha, x) && x_.Matches(x));
    if (!x.size(0)) return;
    cambricon::blas::LaunchScal(queue, tasks_, static_cast<float*>(x.data()),
                                alpha, x.size(0), x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;

  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
