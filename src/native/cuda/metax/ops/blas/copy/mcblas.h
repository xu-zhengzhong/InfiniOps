#ifndef INFINI_OPS_METAX_BLAS_COPY_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_COPY_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Copy, Device::Type::kMetax>
    : public BlasTransfer<MetaxBlas, blas::Copy> {
 public:
  using BlasTransfer<MetaxBlas, blas::Copy>::BlasTransfer;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_COPY_MCBLAS_H_
