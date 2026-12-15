#ifndef INFINI_OPS_CAMBRICON_BLAS_GEMV_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_GEMV_KERNEL_H_

#include "base/blas_gemv.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Gemv, Device::Type::kCambricon> : public blas::Gemv {
 public:
  static bool supports(const Tensor& a, const Tensor& x, bool trans, float,
                       float, const Tensor& y) {
    return cambricon::blas::ValidMatrix(a) &&
           cambricon::blas::ValidView(x, 1) &&
           cambricon::blas::ValidView(y, 1) && a.device() == x.device() &&
           a.device() == y.device() && a.size(trans ? 0 : 1) == x.size(0) &&
           a.size(trans ? 1 : 0) == y.size(0) &&
           cambricon::blas::Disjoint(a, y) && cambricon::blas::Disjoint(x, y);
  }

  Operator(const Tensor a, const Tensor x, bool trans, float alpha, float beta,
           Tensor y)
      : blas::Gemv{a, x, trans, alpha, beta, y},
        a_{a},
        x_{x},
        y_{y},
        tasks_{
            cambricon::blas::TaskCount(a.device(), x.size(0) ? y.size(0) : 0)},
        trans_{trans} {}

  void operator()(const Tensor a, const Tensor x, bool trans, float alpha,
                  float beta, Tensor y) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        a.device(), stream_,
        supports(a, x, trans, alpha, beta, y) && a_.Matches(a) &&
            x_.Matches(x) && y_.Matches(y) && trans == trans_);
    if (!x.size(0) || !y.size(0) || (alpha == 0.0f && beta == 1.0f)) return;
    cambricon::blas::LaunchGemv(
        queue, tasks_, static_cast<const float*>(a.data()),
        static_cast<const float*>(x.data()), static_cast<float*>(y.data()),
        alpha, beta, y.size(0), x.size(0), a.stride(trans ? 1 : 0),
        a.stride(trans ? 0 : 1), x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout a_;

  cambricon::blas::Layout x_;

  cambricon::blas::Layout y_;

  uint32_t tasks_;

  bool trans_;
};

}  // namespace infini::ops

#endif
