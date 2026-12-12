#ifndef INFINI_OPS_NVIDIA_TO_DENSE_KERNEL_H_
#define INFINI_OPS_NVIDIA_TO_DENSE_KERNEL_H_

#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/to_dense/kernel.h"

namespace infini::ops {

struct NvidiaToDenseBackend : Runtime<Device::Type::kNvidia> {
  static constexpr auto GetLastError = cudaGetLastError;
};

template <>
class Operator<ToDense, Device::Type::kNvidia>
    : public CudaToDense<NvidiaToDenseBackend> {
 public:
  using CudaToDense<NvidiaToDenseBackend>::CudaToDense;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NVIDIA_TO_DENSE_KERNEL_H_
