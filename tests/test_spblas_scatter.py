import pytest

import infini.ops as ops

from tests.spblas_vector import VectorCases


@pytest.mark.skipif(not hasattr(ops, "SpblasScatter"), reason="sparse Scatter disabled")
class TestSpblasScatter(VectorCases):
    gather = False
    operator = getattr(ops, "SpblasScatter", None)

    def args(self, x, y):
        return x, y

    def invoke(self, x, y, **kwargs):
        ops.spblas_scatter(x, y, **kwargs)

    def reference(self, dense, values, coordinates):
        dense[coordinates] = values
