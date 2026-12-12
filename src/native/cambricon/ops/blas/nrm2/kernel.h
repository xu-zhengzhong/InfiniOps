#ifndef INFINI_OPS_CAMBRICON_BLAS_NRM2_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_NRM2_KERNEL_H_

#include "base/blas_nrm2.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Nrm2, Device::Type::kCambricon> : public blas::Nrm2 {
 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    using namespace cambricon::blas;
    return ValidView(x, 1) && ValidView(out, 0) && x.device() == out.device() &&
           Disjoint(x, out);
  }

  Operator(const Tensor x, Tensor out) : blas::Nrm2{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    if (!supports(x, out) || !x_.Matches(x) || !out_.Matches(out)) {
      throw std::invalid_argument(
          "blas::Nrm2: invalid or changed tensor layout or overlap");
    }

    cambricon::blas::LaunchNrm2(cambricon::blas::Queue(x.device(), stream_),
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
