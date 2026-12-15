#ifndef INFINI_OPS_METAX_BLAS_IAMAX_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_IAMAX_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Iamax, Device::Type::kMetax>
    : public BlasUnaryReduction<MetaxBlas, blas::Iamax> {
 public:
  using BlasUnaryReduction<MetaxBlas, blas::Iamax>::BlasUnaryReduction;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_IAMAX_MCBLAS_H_
