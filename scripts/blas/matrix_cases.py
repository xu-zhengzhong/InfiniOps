"""Small physical buffers for direct FP32 mcBLAS Level 2 and 3 probes."""

import torch

from probe_cases import Case

_INVALID_VALUE = 7  # MCBLAS_STATUS_INVALID_VALUE


def _buffer(values):
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _vector(x, inc=2):
    # A negative increment still takes the low address of the physical buffer.
    first, last = x.tolist()

    if inc < 0:
        first, last = last, first

    return _buffer([first, 97, last])


def _matrix(a, *, upper=False):
    # Store two columns with leading dimension three and sentinel padding.
    (a00, a01), (a10, a11) = a.tolist()

    return _buffer([a00, 97 if upper else a10, 97, a01, a11, 97])


def _packed(a):
    return _buffer([a[0, 0], a[0, 1], a[1, 1]])


def _level2(a, t, s):
    x = torch.tensor([2, -4], dtype=torch.float64, device="cpu")
    y = torch.tensor([1, 3], dtype=torch.float64, device="cpu")
    alpha, beta = _buffer(2), _buffer(-1)
    # Both T and S use the same stored upper triangle.
    dense = _matrix(t, upper=True)
    band = _buffer([97, 2, -1, 4])
    packed = _packed(t)

    for variant, trans, inc in (
        ("basic", 0, 2),
        ("trans_c", 2, 2),
        ("negative", 0, -2),
    ):
        op_a, op_t = (a.T, t.T) if trans else (a, t)
        vx, vy = _vector(x, inc), _vector(y)
        tail = (vx, inc, beta, vy, 2)
        args = (trans, 2, 2, alpha, _matrix(a), 3, *tail)
        yield Case("gemv", variant, args, {-2: _vector(2 * (op_a @ x) - y)})
        args = (trans, 2, 2, 0, 1, alpha, band, 2, *tail)
        yield Case("gbmv", variant, args, {-2: _vector(2 * (op_t @ x) - y)})

        product = _vector(op_t @ x, inc)
        solution = _vector(torch.linalg.solve(op_t, x), inc)

        for prefix, storage in (
            ("tr", (dense, 3)),
            ("tb", (1, band, 2)),
            ("tp", (packed,)),
        ):
            args = (1, trans, 0, 2, *storage, vx, inc)
            yield Case(prefix + "mv", variant, args, {-2: product})
            yield Case(prefix + "sv", variant, args, {-2: solution})

            if variant == "basic":
                empty = (1, trans, 0, 0, *storage, vx, inc)
                yield Case(prefix + "mv", "empty", empty, {-2: vx})
                yield Case(prefix + "sv", "empty", empty, {-2: vx})

                # Unit mode must ignore both stored diagonal values.
                unit = (1, trans, 1, 2, *storage, vx, inc)
                unit_t = t.clone().fill_diagonal_(1)
                unit_solution = torch.linalg.solve(unit_t, x)
                yield Case(prefix + "mv", "unit", unit, {-2: _vector(unit_t @ x)})
                yield Case(prefix + "sv", "unit", unit, {-2: _vector(unit_solution)})

        if trans:
            continue

        result = _vector(2 * (s @ x) - y)

        for op, head in (
            ("symv", (1, 2, alpha, dense, 3)),
            ("sbmv", (1, 2, 1, alpha, band, 2)),
            ("spmv", (1, 2, alpha, packed)),
        ):
            yield Case(op, variant, (*head, *tail), {-2: result})

            if variant == "basic":
                yield Case(op, "empty", (1, 0, *head[2:], *tail), {-2: vy})

        xy = torch.outer(x, y)
        args = (2, 2, alpha, vx, inc, vy, 2, _matrix(a), 3)
        yield Case("ger", variant, args, {-2: _matrix(a + 2 * xy)})

        for suffix, extra, update in (
            ("", (), torch.outer(x, x)),
            ("2", (vy, 2), xy + xy.T),
        ):
            head = (1, 2, alpha, vx, inc, *extra)
            updated = s + 2 * update
            result = _matrix(updated, upper=True)
            yield Case("syr" + suffix, variant, (*head, dense, 3), {-2: result})
            result = _packed(updated)
            yield Case("spr" + suffix, variant, (*head, packed), {-1: result})

            if variant == "basic":
                for label, size, coeff in (
                    ("empty", 0, alpha),
                    ("zero_alpha", 2, _buffer(0)),
                ):
                    head = (1, size, coeff, vx, inc, *extra)
                    yield Case("syr" + suffix, label, (*head, dense, 3), {-2: dense})
                    yield Case("spr" + suffix, label, (*head, packed), {-1: packed})

    vx, vy = _vector(x), _vector(y)
    ma = _matrix(a)
    yield Case("ger", "empty", (0, 2, alpha, vx, 2, vy, 2, ma, 3), {-2: ma})
    yield Case("ger", "zero_alpha", (2, 2, _buffer(0), vx, 2, vy, 2, ma, 3), {-2: ma})
    args = (0, 2, 0, 0, 1, alpha, band, 2, vx, 2, beta, vy, 2)
    yield Case("gbmv", "empty", args, {-2: vy})
    nan = float("nan")
    args = (0, 2, 0, alpha, _matrix(a), 3, vx, 2, beta, vy, 2)
    yield Case("gemv", "empty", args, {-2: vy})
    # Keep the full buffers allocated even when testing an invalid leading dimension.
    args = (0, 2, 2, alpha, ma, 1, vx, 2, beta, vy, 2)
    yield Case("gemv", "invalid_lda", args, {-2: vy}, _INVALID_VALUE)
    args = (0, 2, 2, _buffer(0), _buffer([nan] * 6), 3, vx, 2, beta, vy, 2)
    yield Case("gemv", "zero_alpha", args, {-2: _vector(-y)})
    poison = _buffer([nan, 97, nan])
    args = (0, 2, 2, alpha, _matrix(a), 3, vx, 2, _buffer(0), poison, 2)
    yield Case("gemv", "zero_beta", args, {-2: _vector(2 * (a @ x))})


def _level3(a, t, s):
    b = torch.tensor([[1, 3], [-2, 2]], dtype=torch.float64, device="cpu")
    c = torch.tensor([[1, 2], [3, 4]], dtype=torch.float64, device="cpu")
    alpha, beta = _buffer(2), _buffer(-1)
    ma, mb, mc = _matrix(a), _matrix(b), _matrix(c)
    upper = _matrix(t, upper=True)
    args = (0, 1, 2, 2, alpha, upper, 3, mb, 3, beta, mc, 3)
    yield Case("symm", "basic", args, {-2: _matrix(2 * (s @ b) - c)})

    args = (0, 1, 0, 2, alpha, upper, 3, mb, 3, beta, mc, 3)
    yield Case("symm", "empty", args, {-2: mc})
    head = (0, 1, 0, 0, 2, 0, alpha, upper, 3, mb, 3)
    yield Case("trmm", "empty", (*head, mc, 3), {-2: mc})
    yield Case("trsm", "empty", head, {-2: mb})

    for variant, trans in (("basic", 0), ("trans_c", 2)):
        op_a, op_b, op_t = (a.T, b.T, t.T) if trans else (a, b, t)
        args = (trans, 0, 2, 2, 2, alpha, ma, 3, mb, 3, beta, mc, 3)
        yield Case("gemm", variant, args, {-2: _matrix(2 * (op_a @ b) - c)})
        head = (0, 1, trans, 0, 2, 2, alpha, upper, 3, mb, 3)
        product = _matrix(2 * (op_t @ b))
        solution = _matrix(torch.linalg.solve(op_t, 2 * b))
        yield Case("trmm", variant, (*head, mc, 3), {-2: product})
        yield Case("trsm", variant, head, {-2: solution})

        ab = op_a @ op_b.T

        for op, extra, update in (
            ("syrk", (), op_a @ op_a.T),
            ("syr2k", (mb, 3), ab + ab.T),
        ):
            target = _matrix(c, upper=True)
            args = (1, trans, 2, 2, alpha, ma, 3, *extra, beta, target, 3)
            yield Case(op, variant, args, {-2: _matrix(2 * update - c, upper=True)})

    for op, extra in (("syrk", ()), ("syr2k", (mb, 3))):
        args = (1, 0, 2, 0, alpha, ma, 3, *extra, beta, _matrix(c, upper=True), 3)
        yield Case(op, "empty", args, {-2: _matrix(-c, upper=True)})

    zero = _buffer(0)
    poison = _matrix(torch.full_like(c, float("nan")))
    args = (0, 0, 2, 2, 0, alpha, ma, 3, mb, 3, beta, mc, 3)
    yield Case("gemm", "empty", args, {-2: _matrix(-c)})
    args = (0, 0, 2, 2, 2, alpha, ma, 1, mb, 3, beta, mc, 3)
    yield Case("gemm", "invalid_lda", args, {-2: mc}, _INVALID_VALUE)
    args = (0, 0, 2, 2, 2, zero, poison, 3, mb, 3, beta, mc, 3)
    yield Case("gemm", "zero_alpha", args, {-2: _matrix(-c)})
    args = (0, 0, 2, 2, 2, alpha, ma, 3, mb, 3, zero, poison, 3)
    yield Case("gemm", "zero_beta", args, {-2: _matrix(2 * (a @ b))})
    args = (0, 1, 0, 0, 2, 2, zero, upper, 3, poison, 3)
    yield Case("trsm", "zero_alpha", args, {-2: _matrix(torch.zeros_like(b))})


def matrix_cases():
    """Yield direct SDK calls with CPU FP64 references and FP32 buffers."""
    a = torch.tensor([[2, -1], [3, 4]], dtype=torch.float64, device="cpu")
    t = torch.tensor([[2, -1], [0, 4]], dtype=torch.float64, device="cpu")
    s = torch.tensor([[2, -1], [-1, 4]], dtype=torch.float64, device="cpu")

    yield from _level2(a, t, s)
    yield from _level3(a, t, s)
