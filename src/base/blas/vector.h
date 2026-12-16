#ifndef INFINI_OPS_BASE_BLAS_VECTOR_H_
#define INFINI_OPS_BASE_BLAS_VECTOR_H_

#include <cstdint>
#include <limits>

#include "operator.h"

namespace infini::ops::blas::detail {

struct Span {
  std::uintptr_t begin = 0;
  std::uintptr_t end = 0;

  bool Overlaps(const Span& other) const {
    return begin < other.end && other.begin < end;
  }
};

// Include stride gaps in the span, even for disjoint interleaved elements.
inline bool StorageSpan(const Tensor& t, std::size_t n, std::int64_t inc,
                        Span& span) {
  if (t.dtype() != DataType::kFloat32 || t.device().index() < 0 ||
      n > INT32_MAX || inc == 0 || inc < INT32_MIN || inc > INT32_MAX) {
    return false;
  }
  if (n == 0) {
    span = {};
    return true;
  }
  const auto address = reinterpret_cast<std::uintptr_t>(t.data());
  if (!address || address % alignof(float)) return false;
  const auto distance =
      (n - 1) * static_cast<std::uint64_t>(inc < 0 ? -inc : inc);
  constexpr auto kMax = std::numeric_limits<std::uintptr_t>::max();
  if (distance > kMax / sizeof(float)) return false;
  const auto offset = static_cast<std::uintptr_t>(distance) * sizeof(float);
  if (inc < 0 && offset >= address) return false;
  span.begin = inc < 0 ? address - offset : address;
  if (offset > kMax - span.begin ||
      sizeof(float) > kMax - span.begin - offset) {
    return false;
  }
  span.end = span.begin + offset + sizeof(float);
  return true;
}

inline bool VectorSpan(const Tensor& t, Span& span) {
  return t.ndim() == 1 && t.strides().size() == 1 &&
         StorageSpan(t, t.size(0), t.stride(0), span);
}

inline bool ValidAlpha(const Tensor& alpha, const Tensor& out, const Span& ys) {
  Span scalar;
  return alpha.device() == out.device() && alpha.ndim() == 0 &&
         alpha.strides().size() == 0 && StorageSpan(alpha, 1, 1, scalar) &&
         !scalar.Overlaps(ys);
}

inline bool ValidPair(const Tensor& x, const Tensor& y,
                      const Tensor* alpha = nullptr) {
  Span xs, ys;
  if (x.device() != y.device() || x.shape() != y.shape() ||
      !VectorSpan(x, xs) || !VectorSpan(y, ys) || xs.Overlaps(ys)) {
    return false;
  }
  return !alpha || ValidAlpha(*alpha, y, ys);
}

struct VectorLayout {
  explicit VectorLayout(const Tensor& t)
      : device(t.device()),
        n(t.ndim() == 1 ? t.size(0) : 0),
        inc(t.strides().size() == 1 ? t.stride(0) : 0) {}

  bool Matches(const Tensor& t) const {
    return device == t.device() && n == t.size(0) && inc == t.stride(0);
  }

  Device device;
  Tensor::Size n;
  Tensor::Stride inc;
};

// Tensor cache keys omit addresses. Route an invalid alias on a warm call
// through the same provider selection checks as on a cold call.
template <typename Key>
struct VectorCacheKey {
  template <typename... Args>
  ops::detail::CacheKey operator()(const Config& config,
                                   const Args&... args) const {
    return ops::detail::CacheKey::Build(config.implementation_index(),
                                        Key::ValidOperands(args...), args...);
  }
};

}  // namespace infini::ops::blas::detail

#endif  // INFINI_OPS_BASE_BLAS_VECTOR_H_
