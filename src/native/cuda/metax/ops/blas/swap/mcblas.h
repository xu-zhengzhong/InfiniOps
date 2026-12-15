#ifndef INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Swap, Device::Type::kMetax>
    : public BlasTransfer<MetaxBlas, blas::Swap> {
 public:
  using BlasTransfer<MetaxBlas, blas::Swap>::BlasTransfer;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_SWAP_MCBLAS_H_
