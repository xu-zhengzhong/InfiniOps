#ifndef INFINI_OPS_METAX_BLAS_IAMIN_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_IAMIN_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Iamin, Device::Type::kMetax>
    : public BlasUnaryReduction<MetaxBlas, blas::Iamin> {
 public:
  using BlasUnaryReduction<MetaxBlas, blas::Iamin>::BlasUnaryReduction;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_IAMIN_MCBLAS_H_
