#ifndef INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SCAL_KERNEL_H_

#include "base/blas_scal.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Scal, Device::Type::kCambricon> : public blas::Scal {
 public:
  static bool supports(const Tensor& x, float) {
    using namespace cambricon::blas;
    return ValidView(x, 1);
  }

  Operator(Tensor x, float alpha)
      : blas::Scal{x, alpha}, x_{x}, tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(Tensor x, float alpha) const override {
    if (!supports(x, alpha) || !x_.Matches(x)) {
      throw std::invalid_argument(
          "blas::Scal: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0)) return;
    cambricon::blas::LaunchScal(cambricon::blas::Queue(x.device(), stream_),
                                tasks_, static_cast<float*>(x.data()), alpha,
                                x.size(0), x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
