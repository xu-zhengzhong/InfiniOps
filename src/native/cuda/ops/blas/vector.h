#ifndef INFINI_OPS_CUDA_BLAS_VECTOR_H_
#define INFINI_OPS_CUDA_BLAS_VECTOR_H_

#include <stdexcept>
#include <type_traits>

#include "base/blas_asum.h"
#include "base/blas_axpy.h"
#include "base/blas_copy.h"
#include "base/blas_dot.h"
#include "base/blas_iamax.h"
#include "base/blas_iamin.h"
#include "base/blas_nrm2.h"
#include "base/blas_rot.h"
#include "base/blas_rotm.h"
#include "base/blas_scal.h"
#include "base/blas_swap.h"
#include "native/cuda/ops/blas/common.h"

namespace infini::ops {

template <typename Backend>
class BlasAxpy : public blas::Axpy {
 public:
  static bool supports(const Tensor& x, float, const Tensor& y) {
    return blas::detail::ValidPair<Backend>(x, y);
  }

  BlasAxpy(const Tensor x, float alpha, Tensor y)
      : blas::Axpy{x, alpha, y}, x_{x}, y_{y} {}

  void operator()(const Tensor x, float alpha, Tensor y) const override {
    using namespace blas::detail;
    if (!supports(x, alpha, y) || !x_.Matches(x) || !y_.Matches(y))
      throw std::invalid_argument("blas::Axpy: invalid layout or overlap");
    if (!x.size(0) || alpha == 0.0f) return;
    const auto handle = GetHandle<Backend>(x.device(), stream_, false);
    CheckStatus(Backend::BlasSaxpy(handle, static_cast<int>(x.size(0)), &alpha,
                                   static_cast<const float*>(x.data()),
                                   static_cast<int>(x.stride(0)),
                                   static_cast<float*>(y.data()),
                                   static_cast<int>(y.stride(0))),
                "AXPY");
  }

 private:
  blas::detail::Layout x_, y_;
};

template <typename Backend>
class BlasScal : public blas::Scal {
 public:
  static bool supports(const Tensor& x, float) {
    return blas::detail::ValidVector<Backend>(x);
  }

  BlasScal(Tensor x, float alpha) : blas::Scal{x, alpha}, x_{x} {}

  void operator()(Tensor x, float alpha) const override {
    using namespace blas::detail;
    if (!supports(x, alpha) || !x_.Matches(x))
      throw std::invalid_argument("blas::Scal: invalid layout");
    if (!x.size(0)) return;
    const auto handle = GetHandle<Backend>(x.device(), stream_, false);
    CheckStatus(Backend::BlasSscal(handle, static_cast<int>(x.size(0)), &alpha,
                                   static_cast<float*>(x.data()),
                                   static_cast<int>(x.stride(0))),
                "SCAL");
  }

 private:
  blas::detail::Layout x_;
};

template <typename Backend, typename Op>
class BlasTransfer : public Op {
 public:
  static bool supports(const Tensor& x, const Tensor& y) {
    return blas::detail::ValidPair<Backend>(x, y);
  }

  BlasTransfer(Tensor x, Tensor y) : Op{x, y}, x_{x}, y_{y} {}

  void operator()(Tensor x, Tensor y) const override {
    using namespace blas::detail;
    if (!supports(x, y) || !x_.Matches(x) || !y_.Matches(y))
      throw std::invalid_argument("BLAS transfer: invalid layout or overlap");
    if (!x.size(0)) return;
    const auto handle = GetHandle<Backend>(x.device(), this->stream_, false);
    const int n = static_cast<int>(x.size(0));
    const int incx = static_cast<int>(x.stride(0));
    const int incy = static_cast<int>(y.stride(0));
    auto* dst = static_cast<float*>(y.data());
    if constexpr (std::is_same_v<Op, blas::Copy>) {
      CheckStatus(
          Backend::BlasScopy(handle, n, static_cast<const float*>(x.data()),
                             incx, dst, incy),
          "COPY");
    } else {
      CheckStatus(Backend::BlasSswap(handle, n, static_cast<float*>(x.data()),
                                     incx, dst, incy),
                  "SWAP");
    }
  }

 private:
  blas::detail::Layout x_, y_;
};

template <typename Backend>
class BlasRot : public blas::Rot {
 public:
  static bool supports(const Tensor& x, const Tensor& y, float, float) {
    return blas::detail::ValidPair<Backend>(x, y);
  }

  BlasRot(Tensor x, Tensor y, float c, float s)
      : blas::Rot{x, y, c, s}, x_{x}, y_{y} {}

  void operator()(Tensor x, Tensor y, float c, float s) const override {
    using namespace blas::detail;
    if (!supports(x, y, c, s) || !x_.Matches(x) || !y_.Matches(y))
      throw std::invalid_argument("blas::Rot: invalid layout or overlap");
    if (!x.size(0)) return;
    const auto handle = GetHandle<Backend>(x.device(), stream_, false);
    CheckStatus(Backend::BlasSrot(handle, static_cast<int>(x.size(0)),
                                  static_cast<float*>(x.data()),
                                  static_cast<int>(x.stride(0)),
                                  static_cast<float*>(y.data()),
                                  static_cast<int>(y.stride(0)), &c, &s),
                "ROT");
  }

 private:
  blas::detail::Layout x_, y_;
};

template <typename Backend>
class BlasRotm : public blas::Rotm {
 public:
  static bool supports(const Tensor& x, const Tensor& y, const Tensor& param) {
    using namespace blas::detail;
    return ValidPair<Backend>(x, y) && ValidVector<Backend>(param) &&
           param.device() == x.device() && param.size(0) == 5 &&
           param.stride(0) == 1 && Disjoint(param, x) && Disjoint(param, y);
  }

  BlasRotm(Tensor x, Tensor y, const Tensor param)
      : blas::Rotm{x, y, param}, x_{x}, y_{y}, param_{param} {}

  void operator()(Tensor x, Tensor y, const Tensor param) const override {
    using namespace blas::detail;
    if (!supports(x, y, param) || !x_.Matches(x) || !y_.Matches(y) ||
        !param_.Matches(param))
      throw std::invalid_argument("blas::Rotm: invalid layout or overlap");
    if (!x.size(0)) return;
    const auto handle = GetHandle<Backend>(x.device(), stream_, true);
    CheckStatus(Backend::BlasSrotm(handle, static_cast<int>(x.size(0)),
                                   static_cast<float*>(x.data()),
                                   static_cast<int>(x.stride(0)),
                                   static_cast<float*>(y.data()),
                                   static_cast<int>(y.stride(0)),
                                   static_cast<const float*>(param.data())),
                "ROTM");
  }

 private:
  blas::detail::Layout x_, y_, param_;
};

template <typename Backend>
class BlasDot : public blas::Dot {
 public:
  static bool supports(const Tensor& x, const Tensor& y, const Tensor& out) {
    using namespace blas::detail;
    // Both inputs are read-only and may share storage.
    return ValidVector<Backend>(x) && ValidVector<Backend>(y) &&
           ValidView<Backend::kDeviceType>(out, 0) &&
           x.device() == y.device() && x.device() == out.device() &&
           x.size(0) == y.size(0) && Disjoint(x, out) && Disjoint(y, out);
  }

  BlasDot(const Tensor x, const Tensor y, Tensor out)
      : blas::Dot{x, y, out}, x_{x}, y_{y}, out_{out} {}

  void operator()(const Tensor x, const Tensor y, Tensor out) const override {
    using namespace blas::detail;
    if (!supports(x, y, out) || !x_.Matches(x) || !y_.Matches(y) ||
        !out_.Matches(out))
      throw std::invalid_argument("blas::Dot: invalid layout or overlap");
    const auto handle = GetHandle<Backend>(x.device(), stream_, true);
    CheckStatus(Backend::BlasSdot(handle, static_cast<int>(x.size(0)),
                                  static_cast<const float*>(x.data()),
                                  static_cast<int>(x.stride(0)),
                                  static_cast<const float*>(y.data()),
                                  static_cast<int>(y.stride(0)),
                                  static_cast<float*>(out.data())),
                "DOT");
  }

 private:
  blas::detail::Layout x_, y_, out_;
};

template <typename Backend, typename Op>
class BlasUnaryReduction : public Op {
  static constexpr bool kIndex =
      std::is_same_v<Op, blas::Iamax> || std::is_same_v<Op, blas::Iamin>;
  using Result = std::conditional_t<kIndex, int, float>;

 public:
  static bool supports(const Tensor& x, const Tensor& out) {
    using namespace blas::detail;
    constexpr auto dtype = kIndex ? DataType::kInt32 : DataType::kFloat32;
    return ValidVector<Backend>(x) &&
           ValidView<Backend::kDeviceType>(out, 0, dtype) &&
           x.device() == out.device() && Disjoint(x, out);
  }

  BlasUnaryReduction(const Tensor x, Tensor out)
      : Op{x, out}, x_{x}, out_{out} {}

  void operator()(const Tensor x, Tensor out) const override {
    using namespace blas::detail;
    if (!supports(x, out) || !x_.Matches(x) || !out_.Matches(out))
      throw std::invalid_argument("BLAS reduction: invalid layout or overlap");
    const auto handle = GetHandle<Backend>(x.device(), this->stream_, true);
    const int n = static_cast<int>(x.size(0));
    const int incx = static_cast<int>(x.stride(0));
    const auto* input = static_cast<const float*>(x.data());
    auto* result = static_cast<Result*>(out.data());
    if constexpr (std::is_same_v<Op, blas::Asum>) {
      CheckStatus(Backend::BlasSasum(handle, n, input, incx, result), "ASUM");
    } else if constexpr (std::is_same_v<Op, blas::Nrm2>) {
      CheckStatus(Backend::BlasSnrm2(handle, n, input, incx, result), "NRM2");
    } else if constexpr (std::is_same_v<Op, blas::Iamax>) {
      CheckStatus(Backend::BlasIsamax(handle, n, input, incx, result), "IAMAX");
    } else {
      static_assert(std::is_same_v<Op, blas::Iamin>);
      CheckStatus(Backend::BlasIsamin(handle, n, input, incx, result), "IAMIN");
    }
  }

 private:
  blas::detail::Layout x_, out_;
};

}  // namespace infini::ops

#endif
