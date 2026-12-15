#ifndef INFINI_OPS_METAX_BLAS_MCBLAS_H_
#define INFINI_OPS_METAX_BLAS_MCBLAS_H_

#include "native/cuda/metax/blas.h"

namespace infini::ops {

// Separate registration headers keep `public_api_only` effective in batches.
struct MetaxBlas : Blas<Device::Type::kMetax> {
  static constexpr auto BlasSetPointerMode = mcblasSetPointerMode;

  static constexpr auto BLAS_POINTER_MODE_HOST = MCBLAS_POINTER_MODE_HOST;

  static constexpr auto BLAS_POINTER_MODE_DEVICE = MCBLAS_POINTER_MODE_DEVICE;

  static constexpr auto BlasSaxpy = mcblasSaxpy;

  static constexpr auto BlasSscal = mcblasSscal;

  static constexpr auto BlasScopy = mcblasScopy;

  static constexpr auto BlasSswap = mcblasSswap;

  static constexpr auto BlasSrot = mcblasSrot;

  static constexpr auto BlasSrotm = mcblasSrotm;

  static constexpr auto BlasSdot = mcblasSdot;

  static constexpr auto BlasSasum = mcblasSasum;

  static constexpr auto BlasSnrm2 = mcblasSnrm2;

  static constexpr auto BlasIsamax = mcblasIsamax;

  static constexpr auto BlasIsamin = mcblasIsamin;

  static constexpr auto BlasSgemv = mcblasSgemv;

  static constexpr auto BlasSger = mcblasSger;

  static constexpr auto BlasSgeam = mcblasSgeam;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_BLAS_MCBLAS_H_
