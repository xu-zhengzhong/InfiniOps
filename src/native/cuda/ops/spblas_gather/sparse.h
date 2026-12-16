#ifndef INFINI_OPS_CUDA_SPBLAS_GATHER_SPARSE_H_
#define INFINI_OPS_CUDA_SPBLAS_GATHER_SPARSE_H_

#include "base/spblas_gather.h"
#include "native/cuda/sparse_vector.h"

namespace infini::ops {

template <typename Backend>
class CudaSpblasGather : public SpblasGather {
 public:
  using SpblasGather::SpblasGather;

  static bool supports(const Tensor& y, const SparseTensor& x) {
    return y.device().type() == Backend::kDeviceType &&
           detail::SupportsSpblasVector(x, y);
  }

  void operator()(const Tensor y, SparseTensor x) const override {
    detail::CheckSpblasInvocation(y.device().type() == Backend::kDeviceType &&
                                      matches(y, x) &&
                                      detail::ValidSpblasGather(y, x),
                                  "SpblasGather");
    queue_.Submit(x, y, stream_, [](auto handle, auto sparse, auto dense) {
      return Backend::Gather(handle, dense, sparse);
    });
  }

 private:
  mutable CudaSparseVectorQueue<Backend> queue_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_SPBLAS_GATHER_SPARSE_H_
