#ifndef INFINI_OPS_CUDA_BLAS_MATRIX_H_
#define INFINI_OPS_CUDA_BLAS_MATRIX_H_

#include "base/blas_gemv.h"
#include "base/blas_ger.h"
#include "base/blas_sgemm.h"
#include "native/cuda/ops/blas/common.h"

namespace infini::ops {

namespace blas::detail {

// A row-major input is already transposed in the library's column-major view.
template <typename Backend>
auto ColumnOperation(const Tensor& matrix, bool trans) {
  return trans != RowMajor(matrix) ? Backend::BLAS_OP_T : Backend::BLAS_OP_N;
}

}  // namespace blas::detail

template <typename Backend>
class BlasGemv : public blas::Gemv {
 public:
  static bool supports(const Tensor& a, const Tensor& x, bool trans, float,
                       float, const Tensor& y) {
    return blas::detail::ValidBlasMatrix<Backend>(a) &&
           blas::detail::ValidVector<Backend>(x) &&
           blas::detail::ValidVector<Backend>(y) && a.device() == x.device() &&
           a.device() == y.device() && a.size(trans ? 0 : 1) == x.size(0) &&
           a.size(trans ? 1 : 0) == y.size(0) && blas::detail::Disjoint(a, y) &&
           blas::detail::Disjoint(x, y);
  }

  BlasGemv(const Tensor a, const Tensor x, bool trans, float alpha, float beta,
           Tensor y)
      : blas::Gemv{a, x, trans, alpha, beta, y},
        a_{a},
        x_{x},
        y_{y},
        trans_{trans} {}

  void operator()(const Tensor a, const Tensor x, bool trans, float alpha,
                  float beta, Tensor y) const override {
    blas::detail::ValidateCall<Backend>(
        a.device(), supports(a, x, trans, alpha, beta, y) && a_.Matches(a) &&
                        x_.Matches(x) && y_.Matches(y) && trans == trans_);
    if (!x.size(0) || !y.size(0) || (alpha == 0.0f && beta == 1.0f)) return;

    const auto handle =
        blas::detail::GetHandle<Backend>(a.device(), stream_, false);
    const bool row_major = blas::detail::RowMajor(a);
    const int m = static_cast<int>(a.size(row_major ? 1 : 0));
    const int n = static_cast<int>(a.size(row_major ? 0 : 1));
    blas::detail::CheckStatus(
        Backend::BlasSgemv(
            handle, blas::detail::ColumnOperation<Backend>(a, trans), m, n,
            &alpha, static_cast<const float*>(a.data()),
            blas::detail::MatrixLd(a), static_cast<const float*>(x.data()),
            static_cast<int>(x.stride(0)), &beta, static_cast<float*>(y.data()),
            static_cast<int>(y.stride(0))),
        "GEMV");
  }

 private:
  blas::detail::Layout a_;

  blas::detail::Layout x_;

  blas::detail::Layout y_;

  bool trans_;
};

template <typename Backend>
class BlasGer : public blas::Ger {
 public:
  static bool supports(const Tensor& x, const Tensor& y, float,
                       const Tensor& a) {
    return blas::detail::ValidBlasMatrix<Backend>(a) &&
           blas::detail::ValidVector<Backend>(x) &&
           blas::detail::ValidVector<Backend>(y) && a.device() == x.device() &&
           a.device() == y.device() && a.size(0) == x.size(0) &&
           a.size(1) == y.size(0) && blas::detail::Disjoint(a, x) &&
           blas::detail::Disjoint(a, y);
  }

  BlasGer(const Tensor x, const Tensor y, float alpha, Tensor a)
      : blas::Ger{x, y, alpha, a}, x_{x}, y_{y}, a_{a} {}

  void operator()(const Tensor x, const Tensor y, float alpha,
                  Tensor a) const override {
    blas::detail::ValidateCall<Backend>(
        x.device(), supports(x, y, alpha, a) && x_.Matches(x) &&
                        y_.Matches(y) && a_.Matches(a));
    if (!x.size(0) || !y.size(0) || alpha == 0.0f) return;

    const auto handle =
        blas::detail::GetHandle<Backend>(a.device(), stream_, false);
    const bool row_major = blas::detail::RowMajor(a);
    const Tensor& left = row_major ? y : x;
    const Tensor& right = row_major ? x : y;
    blas::detail::CheckStatus(
        Backend::BlasSger(handle, static_cast<int>(left.size(0)),
                          static_cast<int>(right.size(0)), &alpha,
                          static_cast<const float*>(left.data()),
                          static_cast<int>(left.stride(0)),
                          static_cast<const float*>(right.data()),
                          static_cast<int>(right.stride(0)),
                          static_cast<float*>(a.data()),
                          blas::detail::MatrixLd(a)),
        "GER");
  }

 private:
  blas::detail::Layout x_;

  blas::detail::Layout y_;

  blas::detail::Layout a_;
};

template <typename Backend>
class BlasSgemm : public blas::Sgemm {
 public:
  static bool supports(const Tensor& a, const Tensor& b, bool trans_a,
                       bool trans_b, float, float, const Tensor& c) {
    return blas::detail::ValidBlasMatrix<Backend>(a) &&
           blas::detail::ValidBlasMatrix<Backend>(b) &&
           blas::detail::ValidBlasMatrix<Backend>(c) &&
           a.device() == b.device() && a.device() == c.device() &&
           a.size(trans_a ? 1 : 0) == c.size(0) &&
           a.size(trans_a ? 0 : 1) == b.size(trans_b ? 1 : 0) &&
           b.size(trans_b ? 0 : 1) == c.size(1) &&
           blas::detail::Disjoint(a, c) && blas::detail::Disjoint(b, c);
  }

  BlasSgemm(const Tensor a, const Tensor b, bool trans_a, bool trans_b,
            float alpha, float beta, Tensor c)
      : blas::Sgemm{a, b, trans_a, trans_b, alpha, beta, c},
        a_{a},
        b_{b},
        c_{c},
        trans_a_{trans_a},
        trans_b_{trans_b} {}

  void operator()(const Tensor a, const Tensor b, bool trans_a, bool trans_b,
                  float alpha, float beta, Tensor c) const override {
    blas::detail::ValidateCall<Backend>(
        a.device(), supports(a, b, trans_a, trans_b, alpha, beta, c) &&
                        a_.Matches(a) && b_.Matches(b) && c_.Matches(c) &&
                        trans_a == trans_a_ && trans_b == trans_b_);
    const int k = alpha == 0.0f ? 0 : static_cast<int>(a.size(trans_a ? 0 : 1));
    if (!c.size(0) || !c.size(1) || (!k && beta == 1.0f)) return;

    const auto handle =
        blas::detail::GetHandle<Backend>(c.device(), stream_, false);
    const bool row_major = blas::detail::RowMajor(c);
    const int m = static_cast<int>(c.size(row_major ? 1 : 0));
    const int n = static_cast<int>(c.size(row_major ? 0 : 1));
    const int ldc = blas::detail::MatrixLd(c);
    if (!k) {
      // Scale only the logical elements of `c` when `a` or `b` is empty.
      auto* out = static_cast<float*>(c.data());
      const float zero = 0.0f;
      blas::detail::CheckStatus(
          Backend::BlasSgeam(handle, Backend::BLAS_OP_N, Backend::BLAS_OP_N, m,
                             n, &beta, out, ldc, &zero, out, ldc, out, ldc),
          "SGEAM");
      return;
    }

    // For row-major `c`, compute `op(b)^T * op(a)^T`. Each input keeps its
    // own physical leading dimension.
    const Tensor& left = row_major ? b : a;
    const Tensor& right = row_major ? a : b;
    const auto op_left = blas::detail::ColumnOperation<Backend>(
        left, row_major ? !trans_b : trans_a);
    const auto op_right = blas::detail::ColumnOperation<Backend>(
        right, row_major ? !trans_a : trans_b);
    blas::detail::CheckStatus(
        Backend::BlasGemmStridedBatchedEx(
            handle, op_left, op_right, m, n, k, &alpha, left.data(),
            Backend::R_32F, blas::detail::MatrixLd(left), 0, right.data(),
            Backend::R_32F, blas::detail::MatrixLd(right), 0, &beta, c.data(),
            Backend::R_32F, ldc, 0, 1, Backend::BLAS_COMPUTE_32F,
            Backend::BLAS_GEMM_DEFAULT),
        "SGEMM");
  }

 private:
  blas::detail::Layout a_;

  blas::detail::Layout b_;

  blas::detail::Layout c_;

  bool trans_a_;

  bool trans_b_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_BLAS_MATRIX_H_
