import pytest

import infini.ops as ops

from tests.spblas_vector import VectorCases


@pytest.mark.skipif(not hasattr(ops, "SpblasGather"), reason="sparse Gather disabled")
class TestSpblasGather(VectorCases):
    gather = True
    operator = getattr(ops, "SpblasGather", None)

    def args(self, x, y):
        return y, x

    def invoke(self, x, y, **kwargs):
        ops.spblas_gather(y, x, **kwargs)

    def reference(self, dense, values, coordinates):
        values[:] = dense[coordinates]
