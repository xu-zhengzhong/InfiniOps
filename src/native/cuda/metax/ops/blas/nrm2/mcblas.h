#ifndef INFINI_OPS_METAX_BLAS_NRM2_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_NRM2_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Nrm2, Device::Type::kMetax>
    : public BlasUnaryReduction<MetaxBlas, blas::Nrm2> {
 public:
  using BlasUnaryReduction<MetaxBlas, blas::Nrm2>::BlasUnaryReduction;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_NRM2_MCBLAS_H_
