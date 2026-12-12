import pytest
import torch

from tests.blas_utils import VECTOR_CASES
from tests.utils import get_stream


UNARY_CASES = [(n, incx) for n, incx, _ in VECTOR_CASES]


def check_reduction(op, inputs, expected, implementation_index, *, atol=1e-4):
    """Check explicit and default dispatch, including the scalar write bounds."""
    device = inputs[0].device
    dtype = torch.int32 if isinstance(expected, int) else torch.float32
    for kwargs in ({"implementation_index": implementation_index}, {}):
        storage = torch.full((3,), -1234, dtype=dtype, device=device)
        result = op(*inputs, storage[1], stream=get_stream(device), **kwargs)
        assert result is None
        before, actual, after = storage.cpu().tolist()
        assert before == after == -1234
        if dtype == torch.int32:
            assert actual == expected
        else:
            assert actual == pytest.approx(expected, rel=1e-4, abs=atol, nan_ok=True)
