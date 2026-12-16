#ifndef INFINI_OPS_CAMBRICON_SPBLAS_GATHER_KERNEL_H_
#define INFINI_OPS_CAMBRICON_SPBLAS_GATHER_KERNEL_H_

#ifdef INFINI_OPS_HAS_SPARSE

#include "base/spblas_gather.h"
#include "native/cambricon/spblas_vector.h"

namespace infini::ops {

void LaunchSpblasGather(cnrtDim3_t grid, cnrtQueue_t queue,
                        const std::int32_t* indices, const void* dense,
                        void* values, std::size_t size, std::size_t nnz);

template <>
class Operator<SpblasGather, Device::Type::kCambricon, 0>
    : public SpblasGather {
 public:
  using SpblasGather::SpblasGather;

  static bool supports(const Tensor& y, const SparseTensor& x) {
    return y.device().type() == Device::Type::kCambricon &&
           detail::SupportsSpblasVector(x, y);
  }

  void operator()(const Tensor y, SparseTensor x) const override {
    detail::CheckSpblasInvocation(
        y.device().type() == Device::Type::kCambricon && matches(y, x) &&
            detail::ValidSpblasGather(y, x),
        "SpblasGather");
    if (x.nnz() == 0) return;
    infini::rt::DeviceGuard guard(y.device().type(), y.device().index(), true);
    LaunchSpblasGather(cambricon::SpblasVectorGrid(y.device().index()),
                       static_cast<cnrtQueue_t>(stream_),
                       static_cast<const std::int32_t*>(x.indices()->data()),
                       y.data(), const_cast<void*>(x.values().data()),
                       y.size(0), x.nnz());
    cambricon::CheckSpblasStatus(cnrtGetLastError(), "gather launch");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_CAMBRICON_SPBLAS_GATHER_KERNEL_H_
