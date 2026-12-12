import infini.ops
import pytest
import torch

from tests.blas_utils import UPDATE_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasRot"):
    pytest.skip("BlasRot is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
def test_blas_rot(n, incx, incy, device, implementation_index):
    x = Vector(n, incx, device)
    y = Vector(n, incy, device)
    c, s = 0.6, -0.8
    infini.ops.blas_rot(
        x.tensor,
        y.tensor,
        c,
        s,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x0, y0 = x.initial.double(), y.initial.double()
    x.check(c * x0 + s * y0)
    y.check(c * y0 - s * x0)


def test_blas_rot_rejects_overlapping_writes(device, implementation_index):
    x = torch.ones(16, device=device)
    with pytest.raises(ValueError):
        infini.ops.blas_rot(
            x,
            x,
            0.0,
            1.0,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )
