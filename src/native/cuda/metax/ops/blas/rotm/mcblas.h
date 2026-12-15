#ifndef INFINI_OPS_METAX_BLAS_ROTM_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_ROTM_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Rotm, Device::Type::kMetax> : public BlasRotm<MetaxBlas> {
 public:
  using BlasRotm<MetaxBlas>::BlasRotm;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_ROTM_MCBLAS_H_
