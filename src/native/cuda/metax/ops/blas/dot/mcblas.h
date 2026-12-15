#ifndef INFINI_OPS_METAX_BLAS_DOT_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_DOT_MCBLAS_H_

#include "native/cuda/metax/ops/blas/mcblas.h"
#include "native/cuda/ops/blas/vector.h"

namespace infini::ops {

template <>
class Operator<blas::Dot, Device::Type::kMetax> : public BlasDot<MetaxBlas> {
 public:
  using BlasDot<MetaxBlas>::BlasDot;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_DOT_MCBLAS_H_
