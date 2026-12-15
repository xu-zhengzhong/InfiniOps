#ifndef INFINI_OPS_METAX_BLAS_GEMV_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_GEMV_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/matrix.h"

namespace infini::ops {

template <>
class Operator<blas::Gemv, Device::Type::kMetax> : public BlasGemv<MetaxBlas> {
 public:
  using BlasGemv<MetaxBlas>::BlasGemv;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_GEMV_MCBLAS_H_
