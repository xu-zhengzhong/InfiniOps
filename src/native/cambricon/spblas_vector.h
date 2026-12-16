#ifndef INFINI_OPS_CAMBRICON_SPBLAS_VECTOR_H_
#define INFINI_OPS_CAMBRICON_SPBLAS_VECTOR_H_

#include <cnrt.h>
#include <infini/rt/device_guard.h>

#include <cstdio>
#include <cstdlib>
#include <limits>

#include "common/op_utils/spblas_vector.h"
#include "runtime.h"

namespace infini::ops::cambricon {

inline void CheckSpblasStatus(cnrtRet_t status, const char* phase) {
  if (status != Runtime<Device::Type::kCambricon>::kSuccess) {
    std::fprintf(stderr, "Sparse vector %s failed (%d).\n", phase,
                 static_cast<int>(status));
    std::abort();
  }
}

inline cnrtDim3_t SpblasVectorGrid(int device) {
  int cores = 0;
  int clusters = 0;
  CheckSpblasStatus(
      cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, device),
      "core count query");
  CheckSpblasStatus(
      cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, device),
      "cluster count query");
  if (cores <= 0 || clusters <= 0 ||
      cores > std::numeric_limits<int>::max() / clusters) {
    std::fputs("Invalid Cambricon sparse vector launch dimensions.\n", stderr);
    std::abort();
  }
  return {static_cast<unsigned int>(cores * clusters), 1, 1};
}

// One tile of 1,024 int32 coordinates occupies 4 KiB of private NRAM.
inline constexpr std::size_t kSpblasVectorTile = 1024;

}  // namespace infini::ops::cambricon

#endif  // INFINI_OPS_CAMBRICON_SPBLAS_VECTOR_H_
