#ifndef INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_

#include "base/blas_swap.h"
#include "native/cuda/metax/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Swap, Device::Type::kMetax, 0>
    : public blas::metax::Vector<blas::Swap> {
 public:
  using blas::metax::Vector<blas::Swap>::Vector;

  void operator()(Tensor x, Tensor y) const override {
    Submit(supports(x, y) && x_.Matches(x) && y_.Matches(y), "mcblasSswap",
           [&](mcblasHandle_t handle, int n) {
             return mcblasSswap(handle, n, blas::metax::LowAddress(x),
                                static_cast<int>(x_.inc),
                                blas::metax::LowAddress(y),
                                static_cast<int>(y_.inc));
           });
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_
