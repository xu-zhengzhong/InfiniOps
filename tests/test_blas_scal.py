import infini.ops
import pytest
import torch

from tests.blas_utils import VECTOR_CASES, Vector
from tests.utils import get_stream


if not hasattr(infini.ops, "BlasScal"):
    pytest.skip("BlasScal is unavailable in this build", allow_module_level=True)


@pytest.mark.parametrize("n, incx", [(n, incx) for n, incx, _ in VECTOR_CASES])
def test_blas_scal(n, incx, device, implementation_index):
    x = Vector(n, incx, device)
    alpha = -0.75
    infini.ops.blas_scal(
        x.tensor,
        alpha,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    x.check(alpha * x.initial.double())


def test_blas_scal_rejects_invalid_vectors(device, implementation_index):
    x = torch.ones(8, device=device)
    for invalid in (x.half(), x.view(2, 4), x[:1].expand(8), x[0]):
        with pytest.raises(ValueError):
            infini.ops.blas_scal(
                invalid,
                2.0,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
    assert torch.equal(x.cpu(), torch.ones(8))
