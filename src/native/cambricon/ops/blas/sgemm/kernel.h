#ifndef INFINI_OPS_CAMBRICON_BLAS_SGEMM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_BLAS_SGEMM_KERNEL_H_

#include "base/blas_sgemm.h"
#include "native/cambricon/ops/blas/common/contract.h"
#include "native/cambricon/ops/blas/sgemm/launch.h"

namespace infini::ops {

template <>
class Operator<blas::Sgemm, Device::Type::kCambricon> : public blas::Sgemm {
 public:
  static bool supports(const Tensor& a, const Tensor& b, float, float,
                       bool trans_a, bool trans_b, const Tensor& c) {
    using namespace cambricon::blas;
    return ValidMatrix(a) && ValidMatrix(b) && ValidMatrix(c) &&
           a.device() == b.device() && a.device() == c.device() &&
           a.size(trans_a ? 1 : 0) == c.size(0) &&
           a.size(trans_a ? 0 : 1) == b.size(trans_b ? 1 : 0) &&
           b.size(trans_b ? 0 : 1) == c.size(1) && Disjoint(a, c) &&
           Disjoint(b, c);
  }

  Operator(const Tensor a, const Tensor b, float alpha, float beta,
           bool trans_a, bool trans_b, Tensor c)
      : blas::Sgemm{a, b, alpha, beta, trans_a, trans_b, c},
        a_{a},
        b_{b},
        c_{c},
        trans_a_{trans_a},
        trans_b_{trans_b} {
    using namespace cambricon::blas;
    const auto rows = (c.size(0) + kSgemmRows - 1) / kSgemmRows;
    const auto cols = (c.size(1) + kSgemmCols - 1) / kSgemmCols;
    tasks_ = TaskCount(c.device(), rows * cols);
  }

  void operator()(const Tensor a, const Tensor b, float alpha, float beta,
                  bool trans_a, bool trans_b, Tensor c) const override {
    using namespace cambricon::blas;
    if (!supports(a, b, alpha, beta, trans_a, trans_b, c) || !a_.Matches(a) ||
        !b_.Matches(b) || !c_.Matches(c) || trans_a != trans_a_ ||
        trans_b != trans_b_) {
      throw std::invalid_argument(
          "blas::Sgemm: invalid or changed tensor layout or overlap");
    }
    const auto k = alpha == 0.0f ? 0 : a.size(trans_a ? 0 : 1);
    if (!c.size(0) || !c.size(1) || (!k && beta == 1.0f)) return;
    const SgemmParams params{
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
    LaunchSgemm(Queue(c.device(), stream_), tasks_,
                static_cast<const float*>(a.data()),
                static_cast<const float*>(b.data()),
                static_cast<float*>(c.data()), params);
    CheckLaunch();
  }

 private:
  cambricon::blas::Layout a_, b_, c_;
  bool trans_a_, trans_b_;
  uint32_t tasks_;
};

}  // namespace infini::ops

#endif
