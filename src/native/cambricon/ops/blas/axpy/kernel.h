#ifndef INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_AXPY_KERNEL_H_

#include "base/blas_axpy.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Axpy, Device::Type::kCambricon> : public blas::Axpy {
 public:
  static bool supports(const Tensor& x, float, const Tensor& y) {
    using namespace cambricon::blas;
    return VectorPair(x, y);
  }

  Operator(const Tensor x, float alpha, Tensor y)
      : blas::Axpy{x, alpha, y},
        x_{x},
        y_{y},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(const Tensor x, float alpha, Tensor y) const override {
    if (!supports(x, alpha, y) || !x_.Matches(x) || !y_.Matches(y)) {
      throw std::invalid_argument(
          "blas::Axpy: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0) || alpha == 0.0f) return;
    cambricon::blas::LaunchAxpy(cambricon::blas::Queue(x.device(), stream_),
                                tasks_, static_cast<const float*>(x.data()),
                                alpha, static_cast<float*>(y.data()), x.size(0),
                                x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, y_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
