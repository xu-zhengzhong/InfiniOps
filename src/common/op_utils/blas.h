#ifndef INFINI_OPS_COMMON_OP_UTILS_BLAS_H_
#define INFINI_OPS_COMMON_OP_UTILS_BLAS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

#include "common/op_utils/blas_status.h"
#include "data_type.h"
#include "device.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops::blas::detail {

// Validate even when an empty input or a scalar will skip the submission.
template <typename Backend>
void ValidateCall(const Device& device, bool valid) {
  ::infini::ops::detail::RequireSupported(
      valid, "invalid or changed BLAS tensor layout or overlap");
  int current = -1;
  CheckStatus(Backend::GetDevice(&current), "querying the current BLAS device");
  ::infini::ops::detail::RequireSupported(
      device.index() == current, "BLAS tensor is not on the current device");
}

// Retain only geometry. `TensorView` equality ignores the storage address.
class Layout {
 public:
  explicit Layout(Tensor tensor) : view_{std::move(tensor)} {
    view_.data() = nullptr;
  }

  bool Matches(const Tensor& t) const {
    return std::equal_to<Tensor>{}(view_, t);
  }

 private:
  Tensor view_;
};

// The interval includes gaps in strided views. Reject a wrapped end address
// before using it for alias checks, including on cache hits.
struct Span {
  uintptr_t begin;

  uintptr_t end;
};

inline bool GetSpan(const Tensor& t, Span& span) {
  const auto begin = reinterpret_cast<uintptr_t>(t.data());
  span = {begin, begin};
  for (auto dim : t.shape()) {
    if (dim == 0) return true;
  }
  if (!begin || begin % t.element_size() != 0) return false;

  const auto limit = (UINTPTR_MAX - begin) / t.element_size();
  if (limit == 0) return false;
  std::size_t elements = 1;
  for (std::size_t i = 0; i < t.ndim(); ++i) {
    if (t.stride(i) <= 0) return false;
    const auto stride = static_cast<std::size_t>(t.stride(i));
    if (t.size(i) - 1 > (limit - elements) / stride) return false;
    elements += (t.size(i) - 1) * stride;
  }
  span.end += elements * t.element_size();
  return true;
}

template <Device::Type device_type>
inline bool ValidView(const Tensor& t, std::size_t rank,
                      DataType type = DataType::kFloat32) {
  if (t.device().type() != device_type || t.device().index() < 0 ||
      t.dtype() != type || t.ndim() != rank || t.strides().size() != rank)
    return false;
  if (rank == 1 && t.stride(0) <= 0) return false;
  Span span;
  return GetSpan(t, span);
}

inline bool Disjoint(const Tensor& a, const Tensor& b) {
  Span x, y;
  if (!GetSpan(a, x) || !GetSpan(b, y)) return false;
  return x.begin == x.end || y.begin == y.end || x.end <= y.begin ||
         y.end <= x.begin;
}

template <Device::Type device_type>
inline bool VectorPair(const Tensor& x, const Tensor& y) {
  return ValidView<device_type>(x, 1) && ValidView<device_type>(y, 1) &&
         x.device() == y.device() && x.size(0) == y.size(0) && Disjoint(x, y);
}

template <Device::Type device_type>
inline bool ValidMatrix(const Tensor& a) {
  // InfiniRT gives a contiguous (m, 0) matrix strides (0, 1).
  return ValidView<device_type>(a, 2) && a.stride(0) >= 0 && a.stride(1) >= 0 &&
         ((a.stride(1) == 1 &&
           static_cast<std::size_t>(a.stride(0)) >= a.size(1)) ||
          (a.stride(0) == 1 &&
           static_cast<std::size_t>(a.stride(1)) >= a.size(0)));
}

}  // namespace infini::ops::blas::detail

#endif
