#ifndef INFINI_OPS_CUDA_SPBLAS_SCATTER_SPARSE_H_
#define INFINI_OPS_CUDA_SPBLAS_SCATTER_SPARSE_H_

#include "base/spblas_scatter.h"
#include "native/cuda/sparse_vector.h"

namespace infini::ops {

template <typename Backend>
class CudaSpblasScatter : public SpblasScatter {
 public:
  using SpblasScatter::SpblasScatter;

  static bool supports(const SparseTensor& x, const Tensor& y) {
    return x.device().type() == Backend::kDeviceType &&
           detail::SupportsSpblasVector(x, y);
  }

  void operator()(const SparseTensor x, Tensor y) const override {
    detail::CheckSpblasInvocation(x.device().type() == Backend::kDeviceType &&
                                      matches(x, y) &&
                                      detail::ValidSpblasScatter(x, y),
                                  "SpblasScatter");
    queue_.Submit(x, y, stream_, [](auto handle, auto sparse, auto dense) {
      return Backend::Scatter(handle, sparse, dense);
    });
  }

 private:
  mutable CudaSparseVectorQueue<Backend> queue_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_SPBLAS_SCATTER_SPARSE_H_
