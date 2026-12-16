#ifndef INFINI_OPS_METAX_BLAS_VECTOR_H_
#define INFINI_OPS_METAX_BLAS_VECTOR_H_

#include <infini/rt/device_guard.h>
#include <mcblas/mcblas.h>

#include <cassert>
#include <cstdio>
#include <map>
#include <type_traits>

#include "native/cuda/metax/runtime_.h"
#include "tensor.h"

namespace infini::ops::blas::metax {

inline bool Check(mcblasStatus_t status, const char* operation) {
  if (status == MCBLAS_STATUS_SUCCESS) return true;
  std::fprintf(stderr, "%s:%d: %s: error: `%s` failed with mcBLAS status %d.\n",
               __FILE__, __LINE__, __func__, operation,
               static_cast<int>(status));
  assert(false && "A BLAS operation failed.");
  return false;
}

// GEMM uses host scalars. Keep a separate device-mode handle for each
// submitting thread and device, shared only by these BLAS routines.
class DeviceHandle {
 public:
  explicit DeviceHandle(int index) : index_(index) {}

  DeviceHandle(const DeviceHandle&) = delete;

  DeviceHandle& operator=(const DeviceHandle&) = delete;

  ~DeviceHandle() {
    if (!handle_) return;
    infini::rt::DeviceGuard guard(Device::Type::kMetax, index_);
    if (guard.active()) Check(mcblasDestroy(handle_), "mcblasDestroy");
  }

  mcblasHandle_t Bind(void* stream) {
    if (!handle_) {
      mcblasHandle_t handle = nullptr;
      if (!Check(mcblasCreate(&handle), "mcblasCreate")) return nullptr;
      if (!handle) {
        Check(MCBLAS_STATUS_NOT_INITIALIZED, "mcblasCreate");
        return nullptr;
      }
      if (!Check(mcblasSetPointerMode(handle, MCBLAS_POINTER_MODE_DEVICE),
                 "mcblasSetPointerMode")) {
        Check(mcblasDestroy(handle), "mcblasDestroy");
        return nullptr;
      }
      handle_ = handle;
    }
    using Stream = Runtime<Device::Type::kMetax>::Stream;
    if (!Check(mcblasSetStream(handle_, static_cast<Stream>(stream)),
               "mcblasSetStream")) {
      return nullptr;
    }
    return handle_;
  }

 private:
  int index_;

  mcblasHandle_t handle_ = nullptr;
};

inline mcblasHandle_t BindHandle(int index, void* stream) {
  thread_local std::map<int, DeviceHandle> handles;
  return handles.try_emplace(index, index).first->second.Bind(stream);
}

// InfiniRT points to logical element zero. mcBLAS takes the low address.
template <typename T>
auto LowAddress(T& vector) {
  using Element = std::conditional_t<std::is_const_v<T>, const float, float>;
  auto* data = static_cast<Element*>(vector.data());
  const auto inc = vector.stride(0);
  return inc < 0 ? data + (static_cast<Tensor::Index>(vector.size(0)) - 1) * inc
                 : data;
}

template <typename Key>
class Vector : public Key {
 public:
  using Key::Key;

  template <typename... Args>
  static bool supports(const Tensor& first, const Args&... args) {
    return first.device().type() == Device::Type::kMetax &&
           Key::ValidOperands(first, args...);
  }

 protected:
  template <typename Call>
  void Submit(bool valid, const char* routine, Call call) const {
    if (!valid) {
      std::fprintf(stderr,
                   "%s:%d: %s: error: invalid BLAS operands for `%s`.\n",
                   __FILE__, __LINE__, __func__, routine);
      assert(false && "Invalid BLAS operands.");
      return;
    }
    if (!this->x_.n) return;
    const int index = this->x_.device.index();
    infini::rt::DeviceGuard guard(Device::Type::kMetax, index);
    if (!guard.active()) return;
    if (auto handle = BindHandle(index, this->stream_)) {
      Check(call(handle, static_cast<int>(this->x_.n)), routine);
    }
  }
};

}  // namespace infini::ops::blas::metax

#endif  // INFINI_OPS_METAX_BLAS_VECTOR_H_
