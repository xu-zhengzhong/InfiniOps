#ifndef INFINI_OPS_CAMBRICON_BLAS_ROTM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_ROTM_KERNEL_H_

#include "base/blas_rotm.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Rotm, Device::Type::kCambricon> : public blas::Rotm {
 public:
  static bool supports(const Tensor& x, const Tensor& y, const Tensor& param) {
    using namespace cambricon::blas;
    return VectorPair(x, y) && ValidView(param, 1) &&
           param.device() == x.device() && param.size(0) == 5 &&
           param.stride(0) == 1 && Disjoint(param, x) && Disjoint(param, y);
  }

  Operator(Tensor x, Tensor y, const Tensor param)
      : blas::Rotm{x, y, param},
        x_{x},
        y_{y},
        param_{param},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(Tensor x, Tensor y, const Tensor param) const override {
    if (!supports(x, y, param) || !x_.Matches(x) || !y_.Matches(y) ||
        !param_.Matches(param)) {
      throw std::invalid_argument(
          "blas::Rotm: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0)) return;
    cambricon::blas::LaunchRotm(cambricon::blas::Queue(x.device(), stream_),
                                tasks_, static_cast<float*>(x.data()),
                                static_cast<float*>(y.data()),
                                static_cast<const float*>(param.data()),
                                x.size(0), x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, y_, param_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
