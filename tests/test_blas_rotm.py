from math import nan

import infini.ops
import pytest
import torch

from tests.blas_utils import UPDATE_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasRotm"):
    pytest.skip("`BlasRotm` is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx, incy", UPDATE_CASES)
@pytest.mark.parametrize(
    "param, matrix",
    (
        ((-2, nan, nan, nan, nan), ((1, 0), (0, 1))),
        ((-1, 2, 3, -4, 5), ((2, -4), (3, 5))),
        ((0, nan, 3, -4, nan), ((1, -4), (3, 1))),
        ((1, 2, nan, nan, 5), ((2, 1), (-1, 5))),
    ),
)
def test_blas_rotm(n, incx, incy, param, matrix, device, implementation_index):
    x = Vector(n, incx, device)
    y = Vector(n, incy, device)
    coefficients = torch.tensor(param, dtype=torch.float32, device=device)
    infini.ops.blas_rotm(
        coefficients,
        x.tensor,
        y.tensor,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    inputs = torch.stack((x.initial, y.initial)).double()
    expected = torch.tensor(matrix, dtype=torch.float64) @ inputs
    x.check(expected[0])
    y.check(expected[1])
    torch.testing.assert_close(
        coefficients.cpu(), torch.tensor(param, dtype=torch.float32), equal_nan=True
    )


def test_blas_rotm_rejects_invalid_param(device, implementation_index):
    x = torch.ones(10, device=device)
    y = torch.zeros_like(x)
    param = torch.ones(10, device=device)
    prepared = infini.ops.BlasRotm(param[:5], x, y)

    for invalid in (param[:4], param[::2], param[:5].half(), x[:5], y[:5]):
        with pytest.raises(ValueError):
            infini.ops.blas_rotm(
                invalid,
                x,
                y,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )

        with pytest.raises(ValueError):
            prepared(invalid, x, y)

    assert torch.equal(x.cpu(), torch.ones(10))
    assert torch.equal(y.cpu(), torch.zeros(10))
