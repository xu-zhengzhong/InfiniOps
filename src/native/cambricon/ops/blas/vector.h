#ifndef INFINI_OPS_CAMBRICON_BLAS_VECTOR_H_
#define INFINI_OPS_CAMBRICON_BLAS_VECTOR_H_

#include <cnrt.h>
#include <infini/rt/device_guard.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "device.h"
#include "native/cambricon/runtime_.h"
#include "tensor.h"

namespace infini::ops::blas::cambricon {

inline bool Check(cnrtRet_t status, const char* operation) {
  if (status == cnrtSuccess) return true;
  std::fprintf(stderr, "%s:%d: %s: error: `%s` failed with CNRT status %d.\n",
               __FILE__, __LINE__, __func__, operation,
               static_cast<int>(status));
  assert(false && "A BLAS operation failed.");
  return false;
}

template <typename Key>
class Vector : public Key {
 public:
  using Key::Key;

  template <typename... Args>
  static bool supports(const Tensor& first, const Args&... args) {
    return first.device().type() == Device::Type::kCambricon &&
           Key::ValidOperands(first, args...);
  }

 protected:
  template <typename Launch, typename... Args>
  void Submit(bool valid, const char* operation, Launch launch,
              Args... args) const {
    if (!valid) {
      std::fprintf(stderr,
                   "%s:%d: %s: error: invalid BLAS operands for `%s`.\n",
                   __FILE__, __LINE__, __func__, operation);
      assert(false && "Invalid BLAS operands.");
      return;
    }
    if (!this->x_.n) return;

    const int index = this->x_.device.index();
    infini::rt::DeviceGuard guard(Device::Type::kCambricon, index);
    if (!guard.active()) return;
    int clusters = 0;
    int cores = 0;
    if (!Check(cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, index),
               "cnrtDeviceGetAttribute") ||
        !Check(cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, index),
               "cnrtDeviceGetAttribute")) {
      return;
    }
    const auto tasks = std::min<std::size_t>(
        this->x_.n, static_cast<std::size_t>(clusters) * cores);
    const cnrtDim3_t dim{static_cast<unsigned>(tasks), 1, 1};
    using Stream = Runtime<Device::Type::kCambricon>::Stream;
    (void)cnrtGetLastError();
    launch(dim, static_cast<Stream>(this->stream_), this->x_.n, args...);
    Check(cnrtGetLastError(), operation);
  }
};

}  // namespace infini::ops::blas::cambricon

#endif  // INFINI_OPS_CAMBRICON_BLAS_VECTOR_H_
