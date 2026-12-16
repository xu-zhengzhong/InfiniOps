#ifndef INFINI_OPS_BASE_SPBLAS_SCATTER_H_
#define INFINI_OPS_BASE_SPBLAS_SCATTER_H_

#include "operator.h"

#ifdef INFINI_OPS_HAS_SPARSE

namespace infini::ops {

/// Overwrites only the entries of `y` selected by the unique COO coordinates.
class SpblasScatter : public Operator<SpblasScatter> {
 public:
  SpblasScatter(const SparseTensor x, Tensor y)
      : device_{y.device()}, size_{x.shape()[0]}, nnz_{x.nnz()} {}

  bool matches(const SparseTensor& x, const Tensor& y) const {
    return device_ == y.device() && device_ == x.device() &&
           x.layout() == SparseLayout::kCoo && x.shape()[0] == size_ &&
           x.nnz() == nnz_ && y.ndim() == 1 && y.size(0) == size_;
  }

  virtual void operator()(const SparseTensor x, Tensor y) const = 0;

 private:
  const Device device_;

  const Tensor::Size size_;

  const Tensor::Size nnz_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HAS_SPARSE
#endif  // INFINI_OPS_BASE_SPBLAS_SCATTER_H_
