#ifndef INFINI_OPS_CAMBRICON_BLAS_IAMAX_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_IAMAX_KERNEL_H_

#include "base/blas_iamax.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Iamax, Device::Type::kCambricon> : public blas::Iamax {
 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    using namespace cambricon::blas;
    return ValidView(x, 1) && ValidView(out, 0, DataType::kInt32) &&
           x.device() == out.device() && Disjoint(x, out) &&
           x.size(0) <= INT32_MAX;
  }

  Operator(const Tensor x, Tensor out)
      : blas::Iamax{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    if (!supports(x, out) || !x_.Matches(x) || !out_.Matches(out)) {
      throw std::invalid_argument(
          "blas::Iamax: invalid or changed tensor layout or overlap");
    }

    cambricon::blas::LaunchIamax(cambricon::blas::Queue(x.device(), stream_),
                                 static_cast<const float*>(x.data()),
                                 static_cast<int32_t*>(out.data()), x.size(0),
                                 x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, out_;
};

}  // namespace infini::ops

#endif
