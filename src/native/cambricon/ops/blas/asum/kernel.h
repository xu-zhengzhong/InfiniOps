#ifndef INFINI_OPS_CAMBRICON_BLAS_ASUM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_ASUM_KERNEL_H_

#include "base/blas_asum.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Asum, Device::Type::kCambricon> : public blas::Asum {
 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    using namespace cambricon::blas;
    return ValidView(x, 1) && ValidView(out, 0) && x.device() == out.device() &&
           Disjoint(x, out);
  }

  Operator(const Tensor x, Tensor out) : blas::Asum{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    if (!supports(x, out) || !x_.Matches(x) || !out_.Matches(out)) {
      throw std::invalid_argument(
          "blas::Asum: invalid or changed tensor layout or overlap");
    }

    cambricon::blas::LaunchAsum(cambricon::blas::Queue(x.device(), stream_),
                                static_cast<const float*>(x.data()),
                                static_cast<float*>(out.data()), x.size(0),
                                x.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, out_;
};

}  // namespace infini::ops

#endif
