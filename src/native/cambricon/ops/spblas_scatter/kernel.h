#ifndef INFINI_OPS_CAMBRICON_SPBLAS_SCATTER_KERNEL_H_
#define INFINI_OPS_CAMBRICON_SPBLAS_SCATTER_KERNEL_H_

#ifdef INFINI_OPS_HAS_SPARSE

#include "base/spblas_scatter.h"
#include "native/cambricon/spblas_vector.h"

namespace infini::ops {

void LaunchSpblasScatter(cnrtDim3_t grid, cnrtQueue_t queue,
                         const std::int32_t* indices, const void* values,
                         void* dense, std::size_t size, std::size_t nnz);

template <>
class Operator<SpblasScatter, Device::Type::kCambricon, 0>
    : public SpblasScatter {
 public:
  using SpblasScatter::SpblasScatter;

  static bool supports(const SparseTensor& x, const Tensor& y) {
    return x.device().type() == Device::Type::kCambricon &&
           detail::SupportsSpblasVector(x, y);
  }

  void operator()(const SparseTensor x, Tensor y) const override {
    detail::CheckSpblasInvocation(
        x.device().type() == Device::Type::kCambricon && matches(x, y) &&
            detail::ValidSpblasScatter(x, y),
        "SpblasScatter");
    if (x.nnz() == 0) return;
    infini::rt::DeviceGuard guard(x.device().type(), x.device().index(), true);
    LaunchSpblasScatter(cambricon::SpblasVectorGrid(x.device().index()),
                        static_cast<cnrtQueue_t>(stream_),
                        static_cast<const std::int32_t*>(x.indices()->data()),
                        x.values().data(), y.data(), y.size(0), x.nnz());
    cambricon::CheckSpblasStatus(cnrtGetLastError(), "scatter launch");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_CAMBRICON_SPBLAS_SCATTER_KERNEL_H_
