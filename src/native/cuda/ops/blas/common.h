#ifndef INFINI_OPS_CUDA_BLAS_COMMON_H_
#define INFINI_OPS_CUDA_BLAS_COMMON_H_

#include <climits>
#include <map>
#include <stdexcept>
#include <string>

#include "common/op_utils/blas.h"

namespace infini::ops::blas::detail {

// The single-precision BLAS entry points take int lengths, increments and ld.
template <typename Backend>
bool ValidVector(const Tensor& x) {
  return ValidView<Backend::kDeviceType>(x, 1) && x.size(0) <= INT_MAX &&
         x.stride(0) <= INT_MAX;
}

template <typename Backend>
bool ValidPair(const Tensor& x, const Tensor& y) {
  return VectorPair<Backend::kDeviceType>(x, y) && x.size(0) <= INT_MAX &&
         x.stride(0) <= INT_MAX && y.stride(0) <= INT_MAX;
}

template <typename Backend>
bool ValidBlasMatrix(const Tensor& a) {
  return ValidMatrix<Backend::kDeviceType>(a) && a.size(0) <= INT_MAX &&
         a.size(1) <= INT_MAX && a.stride(0) <= INT_MAX &&
         a.stride(1) <= INT_MAX;
}

inline bool RowMajor(const Tensor& a) {
  return a.stride(1) == 1 && static_cast<std::size_t>(a.stride(0)) >= a.size(1);
}

inline int MatrixLd(const Tensor& a) {
  return static_cast<int>(a.stride(RowMajor(a) ? 0 : 1));
}

template <typename Status>
void CheckStatus(Status status, const char* operation) {
  if (status != 0) {
    throw std::runtime_error(std::string("BLAS ") + operation + " failed: " +
                             std::to_string(static_cast<int>(status)));
  }
}

template <typename Backend>
struct HandleOwner {
  explicit HandleOwner(int device) : device{device} {
    const auto status = Backend::BlasCreate(&handle);
    if (status != 0 && handle) Backend::BlasDestroy(handle);
    CheckStatus(status, "handle creation");
    if (!handle) throw std::runtime_error("BLAS returned a null handle");
  }

  HandleOwner(const HandleOwner&) = delete;
  HandleOwner& operator=(const HandleOwner&) = delete;

  ~HandleOwner() {
    // A thread may have submitted work on several devices before it exits.
    int current = -1;
    if (Backend::GetDevice(&current) != Backend::kSuccess) return;
    if (current != device && Backend::SetDevice(device) != Backend::kSuccess)
      return;
    Backend::BlasDestroy(handle);
    if (current != device) Backend::SetDevice(current);
  }

  int device;
  typename Backend::BlasHandle handle{};
};

template <typename Backend>
auto GetHandle(const Device& device, void* stream, bool device_pointers) {
  int current = -1;
  CheckStatus(Backend::GetDevice(&current), "current device query");
  if (current != device.index())
    throw std::invalid_argument("BLAS tensor is not on the current device");

  // Keep pointer mode changes local to the BLAS operators, separate from Gemm.
  thread_local std::map<int, HandleOwner<Backend>> handles;
  const auto handle =
      handles.try_emplace(current, current).first->second.handle;
  CheckStatus(Backend::BlasSetStream(
                  handle, static_cast<typename Backend::Stream>(stream)),
              "stream binding");
  CheckStatus(Backend::BlasSetPointerMode(
                  handle, device_pointers ? Backend::BLAS_POINTER_MODE_DEVICE
                                          : Backend::BLAS_POINTER_MODE_HOST),
              "pointer mode selection");
  return handle;
}

}  // namespace infini::ops::blas::detail

#endif
