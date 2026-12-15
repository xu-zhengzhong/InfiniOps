#ifndef INFINI_OPS_METAX_BLAS_GER_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_GER_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/matrix.h"

namespace infini::ops {

template <>
class Operator<blas::Ger, Device::Type::kMetax> : public BlasGer<MetaxBlas> {
 public:
  using BlasGer<MetaxBlas>::BlasGer;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_GER_MCBLAS_H_
