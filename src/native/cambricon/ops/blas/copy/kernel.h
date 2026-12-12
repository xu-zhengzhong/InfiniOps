#ifndef INFINI_OPS_CAMBRICON_BLAS_COPY_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_COPY_KERNEL_H_

#include "base/blas_copy.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Copy, Device::Type::kCambricon> : public blas::Copy {
 public:
  static bool supports(const Tensor& x, const Tensor& y) {
    using namespace cambricon::blas;
    return VectorPair(x, y);
  }

  Operator(const Tensor x, Tensor y)
      : blas::Copy{x, y},
        x_{x},
        y_{y},
        tasks_{cambricon::blas::VectorTasks(x)} {}

  void operator()(const Tensor x, Tensor y) const override {
    if (!supports(x, y) || !x_.Matches(x) || !y_.Matches(y)) {
      throw std::invalid_argument(
          "blas::Copy: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0)) return;
    cambricon::blas::LaunchCopy(cambricon::blas::Queue(x.device(), stream_),
                                tasks_, static_cast<const float*>(x.data()),
                                static_cast<float*>(y.data()), x.size(0),
                                x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, y_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
