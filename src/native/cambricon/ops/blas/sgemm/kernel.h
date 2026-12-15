#ifndef INFINI_OPS_CAMBRICON_BLAS_SGEMM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SGEMM_KERNEL_H_

#include "base/blas_sgemm.h"
#include "native/cambricon/ops/blas/common/contract.h"
#include "native/cambricon/ops/blas/sgemm/launch.h"

namespace infini::ops {

template <>
class Operator<blas::Sgemm, Device::Type::kCambricon> : public blas::Sgemm {
 public:
  static bool supports(const Tensor& a, const Tensor& b, bool trans_a,
                       bool trans_b, float, float, const Tensor& c) {
    return cambricon::blas::ValidMatrix(a) && cambricon::blas::ValidMatrix(b) &&
           cambricon::blas::ValidMatrix(c) && a.device() == b.device() &&
           a.device() == c.device() && a.size(trans_a ? 1 : 0) == c.size(0) &&
           a.size(trans_a ? 0 : 1) == b.size(trans_b ? 1 : 0) &&
           b.size(trans_b ? 0 : 1) == c.size(1) &&
           cambricon::blas::Disjoint(a, c) && cambricon::blas::Disjoint(b, c);
  }

  Operator(const Tensor a, const Tensor b, bool trans_a, bool trans_b,
           float alpha, float beta, Tensor c)
      : blas::Sgemm{a, b, trans_a, trans_b, alpha, beta, c},
        a_{a},
        b_{b},
        c_{c},
        trans_a_{trans_a},
        trans_b_{trans_b} {
    const auto rows = (c.size(0) + cambricon::blas::kSgemmRows - 1) /
                      cambricon::blas::kSgemmRows;
    const auto cols = (c.size(1) + cambricon::blas::kSgemmCols - 1) /
                      cambricon::blas::kSgemmCols;
    tasks_ = cambricon::blas::TaskCount(c.device(), rows * cols);
  }

  void operator()(const Tensor a, const Tensor b, bool trans_a, bool trans_b,
                  float alpha, float beta, Tensor c) const override {
    const auto queue = cambricon::blas::CheckedQueue(
        a.device(), stream_,
        supports(a, b, trans_a, trans_b, alpha, beta, c) && a_.Matches(a) &&
            b_.Matches(b) && c_.Matches(c) && trans_a == trans_a_ &&
            trans_b == trans_b_);
    const auto k = alpha == 0.0f ? 0 : a.size(trans_a ? 0 : 1);
    if (!c.size(0) || !c.size(1) || (!k && beta == 1.0f)) return;
    const cambricon::blas::SgemmParams params{
        c.size(0),
        c.size(1),
        k,
        static_cast<std::size_t>(a.stride(trans_a ? 1 : 0)),
        static_cast<std::size_t>(a.stride(trans_a ? 0 : 1)),
        static_cast<std::size_t>(b.stride(trans_b ? 1 : 0)),
        static_cast<std::size_t>(b.stride(trans_b ? 0 : 1)),
        static_cast<std::size_t>(c.stride(0)),
        static_cast<std::size_t>(c.stride(1)),
        alpha,
        beta};
    cambricon::blas::LaunchSgemm(queue, tasks_,
                                 static_cast<const float*>(a.data()),
                                 static_cast<const float*>(b.data()),
                                 static_cast<float*>(c.data()), params);
    cambricon::blas::CheckLaunch();
  }

 private:
  cambricon::blas::Layout a_;

  cambricon::blas::Layout b_;

  cambricon::blas::Layout c_;

  bool trans_a_;

  bool trans_b_;

  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
