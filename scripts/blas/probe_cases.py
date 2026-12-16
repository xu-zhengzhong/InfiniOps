"""Small deterministic FP32 fixtures for the direct mcBLAS SDK probe."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Case:
    """Store SDK arguments after the handle and expected writable buffers by index."""

    op: str
    variant: str
    args: tuple[int | torch.Tensor, ...]
    expected: dict[int, torch.Tensor | None]
    expected_status: int = 0


def _vector_cases(variant, n, incx, incy):
    # Keep an allocated sentinel even when the logical vector is empty.
    x = torch.tensor([-3.0, 1.0, 3.0, -1.0])
    y = torch.tensor([4.0, 2.0, -5.0, 6.0])
    alpha = torch.tensor(-2.0)
    c, s = torch.tensor(0.6), torch.tensor(0.8)
    out = torch.tensor(-99.0)
    index = torch.tensor(-99, dtype=torch.int32)

    def storage(values, inc):
        buf = torch.full((max(1, n * abs(inc)),), 101.0)

        if n:
            buf[:: abs(inc)] = values if inc > 0 else values.flip(0)

        return buf

    vx, vy = storage(x, incx), storage(y, incy)
    pair = (n, vx, incx, vy, incy)
    yield Case("copy", variant, pair, {3: storage(x, incy)})
    yield Case("swap", variant, pair, {1: storage(y, incx), 3: storage(x, incy)})
    yield Case(
        "axpy",
        variant,
        (n, alpha, vx, incx, vy, incy),
        {4: storage(alpha * x + y, incy)},
    )
    yield Case(
        "rot",
        variant,
        (*pair, c, s),
        {1: storage(c * x + s * y, incx), 3: storage(c * y - s * x, incy)},
    )
    yield Case(
        "dot", variant, (*pair, out), {-1: torch.dot(x[:n].double(), y[:n].double())}
    )

    for flag in (-2, -1, 0, 1):
        if variant != "basic" and flag != -1:
            continue

        # NaNs in unused coefficient slots expose accidental reads.
        nan = float("nan")
        params, xx, yy = {
            -2: ([nan, nan, nan, nan], x, y),
            -1: ([2, 3, 4, 5], 2 * x + 4 * y, 3 * x + 5 * y),
            0: ([nan, 3, 4, nan], x + 4 * y, 3 * x + y),
            1: ([2, nan, nan, 5], 2 * x + y, -x + 5 * y),
        }[flag]
        param = torch.tensor([flag, *params], dtype=torch.float32)
        label = variant if flag == -1 else f"flag_{flag}"
        yield Case(
            "rotm", label, (*pair, param), {1: storage(xx, incx), 3: storage(yy, incy)}
        )

    if incx < 0 or incy < 0:
        return

    yield Case("scal", variant, (n, alpha, vx, incx), {2: storage(alpha * x, incx)})
    values = x[:n].double()
    yield Case("asum", variant, (n, vx, incx, out), {-1: values.abs().sum()})
    yield Case(
        "nrm2", variant, (n, vx, incx, out), {-1: torch.linalg.vector_norm(values)}
    )

    for op, position in (("iamax", 1), ("iamin", 2)):
        result = torch.tensor(position if n else 0, dtype=torch.int32)
        yield Case(op, variant, (n, vx, incx, index), {-1: result})


def vector_cases():
    """Exercise all Level 1 entries, including ties and device scalar outputs."""
    yield from _vector_cases("basic", 4, 1, 1)
    yield from _vector_cases("strided", 4, 2, 3)
    yield from _vector_cases("empty", 0, 1, 1)
    # Reversing both inputs together can hide a library that ignores the sign.
    yield from _vector_cases("negative_x", 4, -2, 1)
    yield from _vector_cases("negative_y", 4, 1, -2)
    x = torch.tensor([float("nan"), float("inf")])
    y = torch.tensor([1.0, -2.0])
    yield Case("axpy", "zero_alpha", (2, torch.tensor(0.0), x, 1, y, 1), {4: y})

    for values in ([1e20, -1e20], [1e-30, -1e-30]):
        v = torch.tensor(values)
        variant = "large" if values[0] > 1 else "small"
        expected = torch.linalg.vector_norm(v.double())
        yield Case("nrm2", variant, (2, v, 1, torch.tensor(-99.0)), {-1: expected})

    for op in ("iamax", "iamin"):
        # The SDK decides NaN ordering. Record it without imposing an index.
        v = torch.tensor([3.0, float("nan"), 1.0])
        index = torch.tensor(-99, dtype=torch.int32)
        yield Case(op, "nan_order", (3, v, 1, index), {-1: None})
