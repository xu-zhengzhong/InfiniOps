#ifndef INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_
#define INFINI_OPS_CAMBRICON_BLAS_CONTRACT_H_

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "common/op_utils/blas.h"
#include "native/cambricon/common.h"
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
