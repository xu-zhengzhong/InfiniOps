#ifndef INFINI_OPS_BASE_SPBLAS_GATHER_H_
#define INFINI_OPS_BASE_SPBLAS_GATHER_H_

#include "operator.h"

#ifdef INFINI_OPS_HAS_SPARSE

namespace infini::ops {

/// Copies `y[x.indices[0, i]]` into `x.values[i]` without changing indices.
class SpblasGather : public Operator<SpblasGather> {
 public:
  SpblasGather(const Tensor y, SparseTensor x)
      : device_{y.device()}, size_{x.shape()[0]}, nnz_{x.nnz()} {}

  bool matches(const Tensor& y, const SparseTensor& x) const {
    return device_ == y.device() && device_ == x.device() &&
           x.layout() == SparseLayout::kCoo && x.shape()[0] == size_ &&
           x.nnz() == nnz_ && y.ndim() == 1 && y.size(0) == size_;
  }

  virtual void operator()(const Tensor y, SparseTensor x) const = 0;

 private:
  const Device device_;

  const Tensor::Size size_;

  const Tensor::Size nnz_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_BASE_SPBLAS_GATHER_H_
