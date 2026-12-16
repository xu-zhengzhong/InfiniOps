#ifndef INFINI_OPS_TENSOR_H_
#define INFINI_OPS_TENSOR_H_

#include <infini/rt.h>

namespace infini::ops {

using Tensor = infini::rt::TensorView;

#ifdef INFINI_OPS_HAS_SPARSE
using SparseTensor = infini::rt::SparseTensorView;
using SparseLayout = infini::rt::SparseLayout;

/// Checks index contents and may synchronize the supplied stream.
bool CheckSparseTensorInvariants(const SparseTensor& tensor,
                                 void* stream = nullptr);

namespace detail {

template <typename Visitor>
void VisitSparseComponents(const SparseTensor& tensor, Visitor visit) {
  if (tensor.layout() == SparseLayout::kCoo) {
    visit(*tensor.indices());
  } else {
    visit(*tensor.crow_indices());
    visit(*tensor.col_indices());
  }
  visit(tensor.values());
}

}  // namespace detail
#endif

}  // namespace infini::ops

#endif
