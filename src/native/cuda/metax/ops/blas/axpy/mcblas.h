#ifndef INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Axpy, Device::Type::kMetax> : public BlasAxpy<MetaxBlas> {
 public:
  using BlasAxpy<MetaxBlas>::BlasAxpy;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_AXPY_MCBLAS_H_
