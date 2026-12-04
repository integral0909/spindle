"""Matrix products, einsum and a few dense linear algebra routines."""

from __future__ import annotations

import string
from collections.abc import Sequence
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array
from spindle.autograd.function import Context, Function
from spindle.ops._util import add_opt, as_tensor, unbroadcast


class Matmul(Function):
    """Batched matrix product of tensors with at least two dimensions."""

    @staticmethod
    def forward(ctx: Context, a: Array, b: Array) -> Array:
        ctx.save_inputs(0, 1)
        ctx.sa, ctx.sb = a.shape, b.shape
        return np.asarray(np.matmul(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        from spindle.ops.shape import transpose

        a, b = ctx.saved_inputs
        n = ctx.needs_input_grad
        ga = unbroadcast(Matmul.apply(g, transpose(b, -1, -2)), ctx.sa) if n[0] else None
        gb = unbroadcast(Matmul.apply(transpose(a, -1, -2), g), ctx.sb) if n[1] else None
        return ga, gb

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        r = add_opt(
            None if ta is None else Matmul.apply(ta, b),
            None if tb is None else Matmul.apply(a, tb),
        )
        if r is not None and r.shape != out.shape:
            from spindle.ops.shape import expand

            r = expand(r, out.shape)
        return r


class Einsum(Function):
    """Einstein summation on an explicit equation without ellipsis."""

    @staticmethod
    def forward(ctx: Context, *ops: Array, equation: str = "") -> Array:
        ctx.equation = equation
        ctx.save_inputs(*range(len(ops)))
        return np.asarray(np.einsum(equation, *ops, optimize=len(ops) > 2))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, ...]:
        ins, out_sub = ctx.equation.split("->")
        subs = ins.split(",")
        ops = ctx.saved_inputs
        grads: list[Tensor | None] = []
        for i, need in enumerate(ctx.needs_input_grad):
            if not need:
                grads.append(None)
                continue
            si = subs[i]
            if len(set(si)) != len(si):
                raise NotImplementedError("einsum gradient with repeated indices in one operand")
            others = [subs[j] for j in range(len(subs)) if j != i]
            other_ops = [ops[j] for j in range(len(subs)) if j != i]
            avail = set(out_sub).union(*others) if others else set(out_sub)
            present = "".join(c for c in si if c in avail)
            eq = ",".join([out_sub] + others) + "->" + present
            gi = Einsum.apply(g, *other_ops, equation=eq)
            if present != si:
                from spindle.ops.shape import expand, reshape

                shape_full = ops[i].shape
                keep = tuple(shape_full[k] if c in avail else 1 for k, c in enumerate(si))
                gi = expand(reshape(gi, keep), shape_full)
            grads.append(gi)
        return tuple(grads)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, *ts: Tensor | None) -> Tensor | None:
        total: Tensor | None = None
        for i, t in enumerate(ts):
            if t is None:
                continue
            ops = list(ctx.inputs)
            ops[i] = t
            total = add_opt(total, Einsum.apply(*ops, equation=ctx.equation))
        return total


class Inv(Function):
    @staticmethod
    def forward(ctx: Context, a: Array) -> Array:
        ctx.save_output()
        return np.linalg.inv(a)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import transpose

        inv_t = transpose(ctx.saved_output, -1, -2)
        return -Matmul.apply(Matmul.apply(inv_t, g), inv_t)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else -Matmul.apply(Matmul.apply(out, t), out)


class Det(Function):
    @staticmethod
    def forward(ctx: Context, a: Array) -> Array:
        ctx.save_inputs(0)
        ctx.save_output()
        return np.asarray(np.linalg.det(a))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import transpose, unsqueeze

        (a,) = ctx.saved_inputs
        d = ctx.saved_output
        scale = unsqueeze(unsqueeze(g * d, -1), -1)
        return scale * transpose(Inv.apply(a), -1, -2)


class Solve(Function):
    """Solve ``a @ x = b`` for ``x`` where ``b`` has a trailing column dimension."""

    @staticmethod
    def forward(ctx: Context, a: Array, b: Array) -> Array:
        ctx.save_inputs(0)
        ctx.save_output()
        ctx.sa, ctx.sb = a.shape, b.shape
        return np.linalg.solve(a, b)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        from spindle.ops.shape import transpose

        (a,) = ctx.saved_inputs
        x = ctx.saved_output
        gb = Solve.apply(transpose(a, -1, -2), g)
        n = ctx.needs_input_grad
        ga = unbroadcast(-Matmul.apply(gb, transpose(x, -1, -2)), ctx.sa) if n[0] else None
        return ga, (unbroadcast(gb, ctx.sb) if n[1] else None)


class Cholesky(Function):
    """Lower Cholesky factor of a symmetric positive definite matrix."""

    @staticmethod
    def forward(ctx: Context, a: Array) -> Array:
        ctx.save_output()
        return np.linalg.cholesky(a)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import diag_embed, diagonal, transpose, tril

        lo = ctx.saved_output
        phi = Matmul.apply(transpose(lo, -1, -2), g)
        phi = tril(phi) - 0.5 * diag_embed(diagonal(phi, 0, -2, -1))
        linv = Inv.apply(lo)
        s = Matmul.apply(Matmul.apply(transpose(linv, -1, -2), phi), linv)
        return 0.5 * (s + transpose(s, -1, -2))


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def matmul(a: Any, b: Any) -> Tensor:
    """Matrix product with numpy semantics for 1-D operands."""
    from spindle.ops.shape import squeeze, unsqueeze

    a, b = as_tensor(a), as_tensor(b)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul does not accept 0-d tensors")
    a2 = unsqueeze(a, 0) if a.ndim == 1 else a
    b2 = unsqueeze(b, -1) if b.ndim == 1 else b
    out = Matmul.apply(a2, b2)
    if b.ndim == 1:
        out = squeeze(out, -1)
    if a.ndim == 1:
        out = squeeze(out, -2 if b.ndim > 1 else -1)
    return out


mm = matmul
bmm = matmul


def dot(a: Tensor, b: Tensor) -> Tensor:
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("dot expects 1-D tensors")
    return matmul(a, b)


def outer(a: Tensor, b: Tensor) -> Tensor:
    from spindle.ops.shape import reshape

    return reshape(a, (-1, 1)) * reshape(b, (1, -1))


def einsum(equation: str, *operands: Tensor) -> Tensor:
    """Einstein summation. Supports ``...`` with broadcasting."""
    ops = [as_tensor(o) for o in operands]
    eq = equation.replace(" ", "")
    if "->" in eq:
        ins, out = eq.split("->")
    else:
        ins, out = eq, None
    subs = ins.split(",")
    if len(subs) != len(ops):
        raise ValueError("number of operands does not match the equation")
    used = set(c for c in eq if c.isalpha())
    free = [c for c in string.ascii_letters if c not in used]
    if "..." in eq:
        nell = max(o.ndim - (len(s) - 3) for s, o in zip(subs, ops) if "..." in s)
        ell = "".join(free[:nell])
        shapes = []
        for s, o in zip(subs, ops):
            if "..." in s:
                k = o.ndim - (len(s) - 3)
                pos = s.index("...")
                shapes.append((1,) * (nell - k) + o.shape[pos : pos + k])
        bshape = np.broadcast_shapes(*shapes) if shapes else ()
        new_ops = []
        new_subs = []
        from spindle.ops.shape import expand, reshape

        for s, o in zip(subs, ops):
            if "..." in s:
                k = o.ndim - (len(s) - 3)
                pos = s.index("...")
                full = o.shape[:pos] + (1,) * (nell - k) + o.shape[pos:]
                o = reshape(o, full)
                target = o.shape[:pos] + tuple(bshape) + o.shape[pos + nell :]
                o = expand(o, target)
                s = s.replace("...", ell)
            new_ops.append(o)
            new_subs.append(s)
        ops, subs = new_ops, new_subs
        if out is not None:
            out = out.replace("...", ell)
        else:
            rest = sorted(
                c for c in set("".join(subs)) if c not in ell and "".join(subs).count(c) == 1
            )
            out = ell + "".join(rest)
    if out is None:
        joined = "".join(subs)
        out = "".join(sorted(c for c in set(joined) if joined.count(c) == 1))
    return Einsum.apply(*ops, equation=",".join(subs) + "->" + out)


def tensordot(a: Tensor, b: Tensor, dims: Any = 2) -> Tensor:
    letters = iter(string.ascii_lowercase)
    sa = [next(letters) for _ in range(a.ndim)]
    sb = [next(letters) for _ in range(b.ndim)]
    if isinstance(dims, int):
        pa = list(range(a.ndim - dims, a.ndim))
        pb = list(range(dims))
    else:
        pa, pb = [list(d) if isinstance(d, Sequence) else [d] for d in dims]
    for i, j in zip(pa, pb):
        sb[j] = sa[i]
    out = [c for k, c in enumerate(sa) if k not in pa] + [
        c for k, c in enumerate(sb) if k not in pb
    ]
    return Einsum.apply(a, b, equation="".join(sa) + "," + "".join(sb) + "->" + "".join(out))


def trace(a: Tensor) -> Tensor:
    from spindle.ops.reduction import sum as _sum
    from spindle.ops.shape import diagonal

    return _sum(diagonal(a, 0, -2, -1), -1)


def inv(a: Tensor) -> Tensor:
    return Inv.apply(a)


def det(a: Tensor) -> Tensor:
    return Det.apply(a)


def solve(a: Tensor, b: Tensor) -> Tensor:
    from spindle.ops.shape import squeeze, unsqueeze

    if b.ndim == a.ndim - 1:
        return squeeze(Solve.apply(a, unsqueeze(b, -1)), -1)
    return Solve.apply(a, b)


def cholesky(a: Tensor) -> Tensor:
    return Cholesky.apply(a)
