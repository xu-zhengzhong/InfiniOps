#ifndef INFINI_OPS_CAMBRICON_BLAS_ROT_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_ROT_KERNEL_H_

#include "base/blas_rot.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Rot, Device::Type::kCambricon> : public blas::Rot {
 public:
  static bool supports(const Tensor& x, const Tensor& y, float, float) {
    using namespace cambricon::blas;
    return VectorPair(x, y);
  }

  Operator(Tensor x, Tensor y, float c, float s)
      : blas::Rot{x, y, c, s},
        x_{x},
        y_{y},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(Tensor x, Tensor y, float c, float s) const override {
    if (!supports(x, y, c, s) || !x_.Matches(x) || !y_.Matches(y)) {
      throw std::invalid_argument(
          "blas::Rot: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0)) return;
    cambricon::blas::LaunchRot(cambricon::blas::Queue(x.device(), stream_),
                               tasks_, static_cast<float*>(x.data()),
                               static_cast<float*>(y.data()), c, s, x.size(0),
                               x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, y_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
