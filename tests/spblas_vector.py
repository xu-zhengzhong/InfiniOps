"""Shared exact-write and invocation checks for the two COO vector ops."""

import pytest
import torch

import infini.ops as ops

from tests.utils import get_stream


def vector(device, coordinates=(0, 2, 5), size=6):
    indices = torch.tensor([coordinates], dtype=torch.int32, device=device)
    values = torch.arange(len(coordinates), dtype=torch.float32, device=device)

    return ops.sparse_coo_tensor(indices, values, (size,))


def assert_bytes(actual, expected):
    assert torch.equal(actual.cpu().view(torch.int32), expected.view(torch.int32))


class VectorCases:
    @pytest.mark.parametrize(
        "size, coordinates",
        [
            (0, []),
            (6, []),
            (1, [0]),
            (6, [0, 2, 5]),
            (262145, list(range(0, 262145, 2))),
        ],
        ids=["zero-size", "empty", "single", "base", "tail"],
    )
    def test_exact_writes(self, device, implementation_index, size, coordinates):
        assert device in ("cuda", "mlu")
        assert implementation_index == 0
        assert self.operator.active_implementation_indices(device) == [0]
        assert not self.operator.active_implementation_indices("cpu")
        nnz = len(coordinates)
        dense = torch.arange(size + 2, dtype=torch.float32) + 1
        values = torch.arange(nnz + 2, dtype=torch.float32) - 5
        indices = torch.tensor([-1, *coordinates, -1], dtype=torch.int32)

        if size == 6:
            dense[1:-1] = torch.tensor([2, -3, 4, 5, -6, 7])

        if coordinates == [0, 2, 5]:
            values[1:-1] = torch.tensor([3, 0, -2])

        if size == 1:
            dense[1] = -0.0
            values[1] = -0.0

        y_storage = dense.to(device)
        v_storage = values.to(device)
        i_storage = indices.to(device)
        y = y_storage[1:-1]
        x = ops.sparse_coo_tensor(
            i_storage[1:-1].reshape(1, nnz), v_storage[1:-1], (size,)
        )
        assert ops.check_sparse_tensor_invariants(x)
        self.invoke(
            x, y, implementation_index=implementation_index, stream=get_stream(device)
        )
        self.reference(dense[1:-1], values[1:-1], coordinates)
        assert_bytes(y_storage, dense)
        assert_bytes(v_storage, values)
        assert_bytes(i_storage, indices)

    def test_cache_and_streams(self, device, implementation_index):
        backend = getattr(torch, device)
        streams = [backend.Stream(), backend.Stream()]
        live = []

        for i, stream in enumerate(streams):
            with backend.stream(stream):
                x = vector(device)
                y = torch.arange(6, dtype=torch.float32, device=device) + i
                live.append((x, y))
                self.invoke(x, y, implementation_index=implementation_index)
                x.indices.copy_(
                    torch.tensor([[1, 3, 4]], dtype=torch.int32, device=device)
                )
                self.invoke(
                    x,
                    y,
                    stream=get_stream(device),
                    implementation_index=implementation_index,
                )

        self.operator.clear_cache()

        for i, (x, y) in enumerate(live):
            streams[i].synchronize()
            dense = torch.arange(6, dtype=torch.float32) + i
            values = torch.arange(3, dtype=torch.float32)
            self.reference(dense, values, [0, 2, 5])
            self.reference(dense, values, [1, 3, 4])
            assert_bytes(y, dense)
            assert_bytes(x.values, values)
            assert x.indices.cpu().tolist() == [[1, 3, 4]]

        self.invoke(*live[0], implementation_index=implementation_index)
        backend.current_stream().synchronize()

    def test_prepared_instance(self, device, implementation_index):
        x = vector(device)
        y = torch.arange(6, dtype=torch.float32, device=device)
        op = self.operator(*self.args(x, y))
        new_x = vector(device, (1, 3, 4))
        new_y = y + 9
        op(*self.args(new_x, new_y))
        dense = torch.arange(6, dtype=torch.float32) + 9
        values = torch.arange(3, dtype=torch.float32)
        self.reference(dense, values, [1, 3, 4])
        assert_bytes(new_y, dense)
        assert_bytes(new_x.values, values)
        assert_bytes(x.values, torch.arange(3, dtype=torch.float32))
        assert_bytes(y, torch.arange(6, dtype=torch.float32))

        with pytest.raises(ValueError):
            op(*self.args(vector(device, (2,)), y))

    def test_rejects_overlap_on_cache_hit(self, device, implementation_index):
        y = torch.arange(6, dtype=torch.float32, device=device)
        x = vector(device)
        self.invoke(x, y, implementation_index=implementation_index)
        original = y.cpu()
        aliased = ops.sparse_coo_tensor(x.indices, y[2:5], (6,))

        with pytest.raises(ValueError, match="overlap"):
            self.invoke(aliased, y, implementation_index=implementation_index)

        assert_bytes(y, original)
        storage = torch.zeros(6, device=device)
        indices = storage[:3].view(torch.int32).reshape(1, 3)
        indices.copy_(x.indices)
        output = storage[1:4] if self.gather else x.values
        bad = ops.sparse_coo_tensor(indices, output, (6,))

        with pytest.raises(ValueError, match="overlap"):
            self.invoke(
                bad,
                y if self.gather else storage,
                implementation_index=implementation_index,
            )

        assert indices.cpu().tolist() == [[0, 2, 5]]

    def test_rejects_unsupported(self, device, implementation_index):
        x = vector(device)
        y = torch.ones(6, device=device)
        csr = ops.sparse_csr_tensor(
            torch.tensor([0, 3], dtype=torch.int32, device=device),
            x.indices[0],
            x.values,
            (1, 6),
        )

        for bad in (y[:-1], y.reshape(2, 3), y.half(), y.cpu(), y.repeat(2)[::2]):
            with pytest.raises(ValueError):
                self.invoke(x, bad, implementation_index=implementation_index)

        with pytest.raises(ValueError):
            self.invoke(csr, y, implementation_index=implementation_index)

        with pytest.raises((ValueError, RuntimeError)):
            self.invoke(x, y, implementation_index=8)

        if hasattr(y, "_neg_view"):
            with pytest.raises(ValueError, match="negative"):
                self.invoke(x, y._neg_view(), implementation_index=implementation_index)

        with pytest.raises(TypeError):
            self.invoke(y, y, implementation_index=implementation_index)
