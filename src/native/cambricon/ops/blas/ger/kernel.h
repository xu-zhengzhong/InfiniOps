#ifndef INFINI_OPS_CAMBRICON_BLAS_GER_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_GER_KERNEL_H_

#include "base/blas_ger.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Ger, Device::Type::kCambricon> : public blas::Ger {
 public:
  static bool supports(const Tensor& x, const Tensor& y, float,
                       const Tensor& a) {
    using namespace cambricon::blas;
    return ValidMatrix(a) && ValidView(x, 1) && ValidView(y, 1) &&
           a.device() == x.device() && a.device() == y.device() &&
           a.size(0) == x.size(0) && a.size(1) == y.size(0) && Disjoint(a, x) &&
           Disjoint(a, y);
  }

  Operator(const Tensor x, const Tensor y, float alpha, Tensor a)
      : blas::Ger{x, y, alpha, a},
        x_{x},
        y_{y},
        a_{a},
        tasks_{cambricon::blas::TaskCount(
            a.device(),
            a.stride(1) == 1
                ? x.size(0) * cambricon::blas::VectorBlocks(y.size(0))
                : y.size(0) * cambricon::blas::VectorBlocks(x.size(0)))} {}

  void operator()(const Tensor x, const Tensor y, float alpha,
                  Tensor a) const override {
    if (!supports(x, y, alpha, a) || !x_.Matches(x) || !y_.Matches(y) ||
        !a_.Matches(a)) {
      throw std::invalid_argument(
          "blas::Ger: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0) || !y.size(0) || alpha == 0.0f) return;
    cambricon::blas::LaunchGer(cambricon::blas::Queue(x.device(), stream_),
                               tasks_, static_cast<const float*>(x.data()),
                               static_cast<const float*>(y.data()),
                               static_cast<float*>(a.data()), alpha, x.size(0),
                               y.size(0), a.stride(0), a.stride(1), x.stride(0),
                               y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout x_, y_, a_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
