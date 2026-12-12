#ifndef INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_
#define INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

#include "native/cambricon/common.h"
#include "native/cambricon/ops/blas/common/launch.h"
#include "native/cambricon/runtime_.h"
#include "tensor.h"

namespace infini::ops::cambricon::blas {

// Retain only geometry. TensorView equality ignores the storage address.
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

inline bool ValidView(const Tensor& t, std::size_t rank,
                      DataType type = DataType::kFloat32) {
  if (t.device().type() != Device::Type::kCambricon || t.device().index() < 0 ||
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

inline bool VectorPair(const Tensor& x, const Tensor& y) {
  return ValidView(x, 1) && ValidView(y, 1) && x.device() == y.device() &&
         x.size(0) == y.size(0) && Disjoint(x, y);
}

inline bool ValidMatrix(const Tensor& a) {
  // InfiniRT gives a contiguous (m, 0) matrix strides (0, 1).
  return ValidView(a, 2) && a.stride(0) >= 0 && a.stride(1) >= 0 &&
         ((a.stride(1) == 1 &&
           static_cast<std::size_t>(a.stride(0)) >= a.size(1)) ||
          (a.stride(0) == 1 &&
           static_cast<std::size_t>(a.stride(1)) >= a.size(0)));
}

inline uint32_t TaskCount(const Device& device, std::size_t jobs) {
  if (!jobs) return 0;
  int cores = 0, clusters = 0;
  cnrt_utils::GetLaunchConfig(device, &cores, &clusters);
  if (cores <= 0 || clusters <= 0)
    throw std::runtime_error("Cambricon BLAS: unable to query core count");
  return std::min<std::size_t>(jobs,
                               static_cast<std::size_t>(cores) * clusters);
}

inline std::size_t VectorBlocks(std::size_t n) {
  return n / kVectorBlock + (n % kVectorBlock != 0);
}

inline uint32_t VectorTasks(const Tensor& x) {
  return TaskCount(x.device(), VectorBlocks(x.size(0)));
}

inline cnrtQueue_t Queue(const Device& device, void* stream) {
  using Mlu = Runtime<Device::Type::kCambricon>;
  int current = -1;
  if (Mlu::GetDevice(&current) != Mlu::kSuccess)
    throw std::runtime_error("Cambricon BLAS: cannot query current device");
  if (device.index() != current)
    throw std::invalid_argument(
        "Cambricon BLAS: tensor is not on the current device");
  return static_cast<cnrtQueue_t>(stream);
}

inline void CheckLaunch() {
  const auto status = cnrtGetLastError();
  if (status != cnrtSuccess) throw std::runtime_error(cnrtGetErrorStr(status));
}

}  // namespace infini::ops::cambricon::blas

#endif
