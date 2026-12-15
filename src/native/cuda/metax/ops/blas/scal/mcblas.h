#ifndef INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Scal, Device::Type::kMetax> : public BlasScal<MetaxBlas> {
 public:
  using BlasScal<MetaxBlas>::BlasScal;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_SCAL_MCBLAS_H_
