#ifndef INFINI_OPS_CAMBRICON_BLAS_GEMV_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_GEMV_KERNEL_H_

#include "base/blas_gemv.h"
#include "native/cambricon/ops/blas/common/contract.h"

namespace infini::ops {

template <>
class Operator<blas::Gemv, Device::Type::kCambricon> : public blas::Gemv {
 public:
  static bool supports(const Tensor& a, const Tensor& x, float, float,
                       bool trans, const Tensor& y) {
    using namespace cambricon::blas;
    return ValidMatrix(a) && ValidView(x, 1) && ValidView(y, 1) &&
           a.device() == x.device() && a.device() == y.device() &&
           a.size(trans ? 0 : 1) == x.size(0) &&
           a.size(trans ? 1 : 0) == y.size(0) && Disjoint(a, y) &&
           Disjoint(x, y);
  }

  Operator(const Tensor a, const Tensor x, float alpha, float beta, bool trans,
           Tensor y)
      : blas::Gemv{a, x, alpha, beta, trans, y},
        a_{a},
        x_{x},
        y_{y},
        tasks_{
            cambricon::blas::TaskCount(a.device(), x.size(0) ? y.size(0) : 0)},
        trans_{trans} {}

  void operator()(const Tensor a, const Tensor x, float alpha, float beta,
                  bool trans, Tensor y) const override {
    if (!supports(a, x, alpha, beta, trans, y) || !a_.Matches(a) ||
        !x_.Matches(x) || !y_.Matches(y) || trans != trans_) {
      throw std::invalid_argument(
          "blas::Gemv: invalid or changed tensor layout or overlap");
    }
    if (!x.size(0) || !y.size(0) || (alpha == 0.0f && beta == 1.0f)) return;
    cambricon::blas::LaunchGemv(
        cambricon::blas::Queue(x.device(), stream_), tasks_,
        static_cast<const float*>(a.data()),
        static_cast<const float*>(x.data()), static_cast<float*>(y.data()),
        alpha, beta, y.size(0), x.size(0), a.stride(trans ? 1 : 0),
        a.stride(trans ? 0 : 1), x.stride(0), y.stride(0));
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout a_, x_, y_;
  uint32_t tasks_;
  bool trans_;
};

}  // namespace infini::ops

#endif
