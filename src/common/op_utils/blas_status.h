#ifndef INFINI_OPS_COMMON_OP_UTILS_BLAS_STATUS_H_
#define INFINI_OPS_COMMON_OP_UTILS_BLAS_STATUS_H_

#include <stdexcept>
#include <string>

namespace infini::ops::blas::detail {

// Share GEMM's status handling across runtime and BLAS submissions.
template <typename Status>
void CheckStatus(Status status, const char* operation) {
  if (status != 0) {
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(static_cast<int>(status)));
  }
}

template <typename Backend>
auto CreateHandle(const char* operation) {
  typename Backend::BlasHandle handle{};
  const auto status = Backend::BlasCreate(&handle);
  if (status != 0 && handle != nullptr) Backend::BlasDestroy(handle);
  CheckStatus(status, operation);
  if (handle == nullptr) {
    throw std::runtime_error(std::string(operation) +
                             " returned a null handle");
  }
  return handle;
}

}  // namespace infini::ops::blas::detail

#endif
