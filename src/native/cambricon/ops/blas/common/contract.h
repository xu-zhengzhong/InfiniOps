#ifndef INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_
#define INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_

#include <algorithm>
#include <cstdint>

#include "common/op_utils/blas.h"
#include "native/cambricon/ops/blas/common/launch.h"
#include "native/cambricon/runtime_.h"
#include "tensor.h"

namespace infini::ops::cambricon::blas {

namespace contract = infini::ops::blas::detail;
using contract::Disjoint;
using contract::Layout;

inline bool ValidView(const Tensor& t, std::size_t rank,
                      DataType type = DataType::kFloat32) {
  return contract::ValidView<Device::Type::kCambricon>(t, rank, type);
}

inline bool VectorPair(const Tensor& x, const Tensor& y) {
  return contract::VectorPair<Device::Type::kCambricon>(x, y);
}

inline bool ValidMatrix(const Tensor& a) {
  return contract::ValidMatrix<Device::Type::kCambricon>(a);
}

inline uint32_t TaskCount(const Device& device, std::size_t jobs) {
  if (!jobs) return 0;
  int cores = 0, clusters = 0;
  contract::CheckStatus(
      cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, device.index()),
      "querying Cambricon cores per cluster");
  contract::CheckStatus(
      cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, device.index()),
      "querying Cambricon clusters");
  ::infini::ops::detail::RequireSupported(cores > 0 && clusters > 0,
                                          "invalid Cambricon core count");
  return std::min<std::size_t>(jobs,
                               static_cast<std::size_t>(cores) * clusters);
}

inline std::size_t VectorBlocks(std::size_t n) {
  return n / kVectorBlock + (n % kVectorBlock != 0);
}

inline uint32_t VectorTasks(const Tensor& x) {
  return TaskCount(x.device(), VectorBlocks(x.size(0)));
}

inline cnrtQueue_t CheckedQueue(const Device& device, void* stream,
                                bool valid) {
  contract::ValidateCall<Runtime<Device::Type::kCambricon>>(device, valid);
  return static_cast<cnrtQueue_t>(stream);
}

inline void CheckLaunch() {
  contract::CheckStatus(cnrtGetLastError(),
                        "launching a Cambricon BLAS kernel");
}

}  // namespace infini::ops::cambricon::blas

#endif
