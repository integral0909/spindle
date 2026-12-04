"""Shape and layout operations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array, Shape
from spindle.autograd.function import Context, Function
from spindle.ops._util import as_tensor, norm_dim, norm_dims


class Reshape(Function):
    """Reshape. Returns a view when numpy can do so without a copy."""

    is_view = True

    @staticmethod
    def forward(ctx: Context, x: Array, shape: Shape = ()) -> Array:
        ctx.in_shape = x.shape
        return x.reshape(shape)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        return Reshape.apply(g, shape=ctx.in_shape)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Reshape.apply(t, shape=out.shape)


class Permute(Function):
    is_view = True

    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = ()) -> Array:
        ctx.dims = dims
        return np.transpose(x, dims)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        inv = tuple(int(i) for i in np.argsort(ctx.dims))
        return Permute.apply(g, dims=inv)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Permute.apply(t, dims=ctx.dims)


class Expand(Function):
    """Broadcast to a larger shape. The result is a read-only view."""

    is_view = True

    @staticmethod
    def forward(ctx: Context, x: Array, shape: Shape = ()) -> Array:
        ctx.in_shape = x.shape
        return np.broadcast_to(x, shape)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops._util import unbroadcast

        return unbroadcast(g, ctx.in_shape)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Expand.apply(t, shape=out.shape)


class Concat(Function):
    @staticmethod
    def forward(ctx: Context, *xs: Array, dim: int = 0) -> Array:
        ctx.dim = dim
        ctx.sizes = [x.shape[dim] for x in xs]
        return np.concatenate(xs, axis=dim)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, ...]:
        out: list[Tensor | None] = []
        start = 0
        for size, need in zip(ctx.sizes, ctx.needs_input_grad):
            if need:
                out.append(narrow(g, ctx.dim, start, size))
            else:
                out.append(None)
            start += size
        return tuple(out)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, *ts: Tensor | None) -> Tensor | None:
        if all(t is None for t in ts):
            return None
        parts = [
            t if t is not None else Tensor._wrap(np.zeros(x.shape, dtype=out._data.dtype))
            for t, x in zip(ts, ctx.inputs)
        ]
        return Concat.apply(*parts, dim=ctx.dim)


class Flip(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = ()) -> Array:
        ctx.dims = dims
        return np.asarray(np.flip(x, dims).copy())

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        return Flip.apply(g, dims=ctx.dims)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Flip.apply(t, dims=ctx.dims)


class Roll(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, shifts: Any = 0, dims: Any = None) -> Array:
        ctx.shifts, ctx.dims = shifts, dims
        return np.roll(x, shifts, dims)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        s = ctx.shifts
        neg = tuple(-v for v in s) if isinstance(s, tuple) else -s
        return Roll.apply(g, shifts=neg, dims=ctx.dims)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Roll.apply(t, shifts=ctx.shifts, dims=ctx.dims)


class Pad(Function):
    """Constant padding. ``widths`` is a numpy style ((before, after), ...) tuple."""

    @staticmethod
    def forward(
        ctx: Context, x: Array, widths: tuple[tuple[int, int], ...] = (), value: float = 0.0
    ) -> Array:
        ctx.widths = widths
        ctx.in_shape = x.shape
        return np.pad(x, widths, mode="constant", constant_values=value)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.indexing import getitem

        key = tuple(slice(b, b + s) for (b, _), s in zip(ctx.widths, ctx.in_shape))
        return getitem(g, key)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Pad.apply(t, widths=ctx.widths, value=0.0)


class Repeat(Function):
    """Tile the tensor ``reps`` times along each dimension."""

    @staticmethod
    def forward(ctx: Context, x: Array, reps: tuple[int, ...] = ()) -> Array:
        ctx.in_shape = x.shape
        ctx.reps = reps
        return np.tile(x, reps)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        reps = ctx.reps
        shape = (1,) * (len(reps) - len(ctx.in_shape)) + tuple(ctx.in_shape)
        inter: list[int] = []
        for r, s in zip(reps, shape):
            inter.extend([r, s])
        gg = reshape(g, tuple(inter))
        from spindle.ops.reduction import sum as _sum

        gg = _sum(gg, tuple(range(0, 2 * len(reps), 2)))
        return reshape(gg, ctx.in_shape)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Repeat.apply(t, reps=ctx.reps)


class Tri(Function):
    """Lower (``upper=False``) or upper triangle of the last two dimensions."""

    @staticmethod
    def forward(ctx: Context, x: Array, k: int = 0, upper: bool = False) -> Array:
        ctx.k, ctx.upper = k, upper
        return np.triu(x, k) if upper else np.tril(x, k)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        return Tri.apply(g, k=ctx.k, upper=ctx.upper)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Tri.apply(t, k=ctx.k, upper=ctx.upper)


class Diagonal(Function):
    """Diagonal of two dimensions, moved to the end (numpy convention)."""

    @staticmethod
    def forward(ctx: Context, x: Array, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Array:
        ctx.in_shape = x.shape
        ctx.args = (offset, dim1, dim2)
        return np.asarray(np.diagonal(x, offset, dim1, dim2).copy())

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        o, d1, d2 = ctx.args
        return DiagonalScatter.apply(g, shape=ctx.in_shape, offset=o, dim1=d1, dim2=d2)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        o, d1, d2 = ctx.args
        return Diagonal.apply(t, offset=o, dim1=d1, dim2=d2)


class DiagonalScatter(Function):
    """Place values on a diagonal of a zero tensor (adjoint of Diagonal)."""

    @staticmethod
    def forward(
        ctx: Context, v: Array, shape: Shape = (), offset: int = 0, dim1: int = 0, dim2: int = 1
    ) -> Array:
        ctx.args = (offset, dim1, dim2)
        out = np.zeros(shape, dtype=v.dtype)
        view = np.diagonal(out, offset, dim1, dim2)
        view.setflags(write=True)
        view[...] = v
        return out

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        o, d1, d2 = ctx.args
        return Diagonal.apply(g, offset=o, dim1=d1, dim2=d2)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        o, d1, d2 = ctx.args
        return DiagonalScatter.apply(t, shape=out.shape, offset=o, dim1=d1, dim2=d2)


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def _infer_shape(shape: Sequence[int], numel: int) -> Shape:
    shape = list(shape)
    if shape.count(-1) > 1:
        raise ValueError("only one dimension can be -1")
    if -1 in shape:
        known = 1
        for s in shape:
            if s != -1:
                known *= s
        if known == 0 or numel % known:
            raise ValueError(f"cannot reshape {numel} elements into {tuple(shape)}")
        shape[shape.index(-1)] = numel // known
    total = 1
    for s in shape:
        total *= s
    if total != numel:
        raise ValueError(f"cannot reshape {numel} elements into {tuple(shape)}")
    return tuple(shape)


def reshape(x: Tensor, shape: Sequence[int]) -> Tensor:
    s = _infer_shape(shape, x.numel())
    if s == x.shape:
        return x
    return Reshape.apply(x, shape=s)


def view(x: Tensor, shape: Sequence[int]) -> Tensor:
    """Like reshape, but raises when the result would not share memory."""
    out = reshape(x, shape)
    if out is not x and out.numel() > 0 and not np.may_share_memory(out._data, x._data):
        raise RuntimeError("view size is not compatible with the input's strides; use reshape")
    return out


def flatten(x: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    if x.ndim == 0:
        return reshape(x, (1,))
    s = norm_dim(start_dim, x.ndim)
    e = norm_dim(end_dim, x.ndim)
    mid = 1
    for d in x.shape[s : e + 1]:
        mid *= d
    return reshape(x, x.shape[:s] + (mid,) + x.shape[e + 1 :])


def unflatten(x: Tensor, dim: int, sizes: Sequence[int]) -> Tensor:
    d = norm_dim(dim, x.ndim)
    return reshape(x, x.shape[:d] + tuple(sizes) + x.shape[d + 1 :])


def permute(x: Tensor, dims: Sequence[int]) -> Tensor:
    nd = tuple(norm_dim(d, x.ndim) for d in dims)
    if sorted(nd) != list(range(x.ndim)):
        raise ValueError(f"invalid permutation {tuple(dims)} for {x.ndim} dimensions")
    if nd == tuple(range(x.ndim)):
        return x
    return Permute.apply(x, dims=nd)


def transpose(x: Tensor, dim0: int, dim1: int) -> Tensor:
    perm = list(range(x.ndim))
    a, b = norm_dim(dim0, x.ndim), norm_dim(dim1, x.ndim)
    perm[a], perm[b] = perm[b], perm[a]
    return permute(x, perm)


def movedim(x: Tensor, source: Any, destination: Any) -> Tensor:
    src = [source] if isinstance(source, int) else list(source)
    dst = [destination] if isinstance(destination, int) else list(destination)
    order = [i for i in range(x.ndim) if i not in [norm_dim(s, x.ndim) for s in src]]
    pairs = sorted(zip([norm_dim(d, x.ndim) for d in dst], [norm_dim(s, x.ndim) for s in src]))
    for d, s in pairs:
        order.insert(d, s)
    return permute(x, order)


def expand(x: Tensor, shape: Sequence[int]) -> Tensor:
    shape = tuple(shape)
    lead = len(shape) - x.ndim
    if lead < 0:
        raise ValueError(f"cannot expand shape {x.shape} to {shape}")
    full = tuple(x.shape[i - lead] if (s == -1 and i >= lead) else s for i, s in enumerate(shape))
    if full == x.shape:
        return x
    return Expand.apply(x, shape=full)


def broadcast_tensors(*xs: Tensor) -> list[Tensor]:
    shape = np.broadcast_shapes(*[x.shape for x in xs])
    return [expand(x, shape) for x in xs]


def squeeze(x: Tensor, dim: Any = None) -> Tensor:
    if dim is None:
        new = tuple(s for s in x.shape if s != 1)
    else:
        dims = norm_dims(dim, x.ndim)
        new = tuple(s for i, s in enumerate(x.shape) if not (i in dims and s == 1))
    return reshape(x, new)


def unsqueeze(x: Tensor, dim: int) -> Tensor:
    d = norm_dim(dim, x.ndim + 1)
    return reshape(x, x.shape[:d] + (1,) + x.shape[d:])


def cat(xs: Sequence[Tensor], dim: int = 0) -> Tensor:
    xs = [as_tensor(x) for x in xs]
    if not xs:
        raise ValueError("cat needs at least one tensor")
    d = norm_dim(dim, xs[0].ndim)
    if len(xs) == 1:
        return xs[0]
    return Concat.apply(*xs, dim=d)


concat = cat


def stack(xs: Sequence[Tensor], dim: int = 0) -> Tensor:
    xs = [as_tensor(x) for x in xs]
    if not xs:
        raise ValueError("stack needs at least one tensor")
    d = norm_dim(dim, xs[0].ndim + 1)
    return Concat.apply(*[unsqueeze(x, d) for x in xs], dim=d)


def narrow(x: Tensor, dim: int, start: int, length: int) -> Tensor:
    from spindle.ops.indexing import getitem

    d = norm_dim(dim, x.ndim)
    key = (slice(None),) * d + (slice(start, start + length),)
    return getitem(x, key)


def split(x: Tensor, split_size: Any, dim: int = 0) -> list[Tensor]:
    d = norm_dim(dim, x.ndim)
    n = x.shape[d]
    if isinstance(split_size, int):
        sizes = [split_size] * (n // split_size)
        if n % split_size:
            sizes.append(n % split_size)
    else:
        sizes = [int(s) for s in split_size]
        if sum(sizes) != n:
            raise ValueError(f"split sizes {sizes} do not add up to {n}")
    out = []
    start = 0
    for s in sizes:
        out.append(narrow(x, d, start, s))
        start += s
    return out


def chunk(x: Tensor, chunks: int, dim: int = 0) -> list[Tensor]:
    d = norm_dim(dim, x.ndim)
    size = -(-x.shape[d] // chunks)
    return split(x, size, d)


def unbind(x: Tensor, dim: int = 0) -> list[Tensor]:
    from spindle.ops.indexing import getitem

    d = norm_dim(dim, x.ndim)
    return [getitem(x, (slice(None),) * d + (i,)) for i in range(x.shape[d])]


def flip(x: Tensor, dims: Any) -> Tensor:
    return Flip.apply(x, dims=norm_dims(dims, x.ndim))


def roll(x: Tensor, shifts: Any, dims: Any = None) -> Tensor:
    if dims is None:
        return reshape(Roll.apply(flatten(x), shifts=shifts, dims=0), x.shape)
    if isinstance(shifts, int):
        return Roll.apply(x, shifts=shifts, dims=norm_dim(dims, x.ndim))
    return Roll.apply(x, shifts=tuple(shifts), dims=tuple(norm_dim(d, x.ndim) for d in dims))


def pad(x: Tensor, pad: Sequence[int], value: float = 0.0) -> Tensor:
    """Pad with a constant.

    ``pad`` lists (before, after) pairs starting from the last dimension,
    as in ``(left, right, top, bottom)``.
    """
    if len(pad) % 2:
        raise ValueError("pad must have an even number of entries")
    widths = [(0, 0)] * x.ndim
    for i in range(len(pad) // 2):
        widths[x.ndim - 1 - i] = (int(pad[2 * i]), int(pad[2 * i + 1]))
    if any(b < 0 or a < 0 for b, a in widths):
        raise ValueError("negative padding is not supported")
    if all(b == 0 and a == 0 for b, a in widths):
        return x
    return Pad.apply(x, widths=tuple(widths), value=value)


def repeat(x: Tensor, reps: Sequence[int]) -> Tensor:
    reps = tuple(int(r) for r in reps)
    if len(reps) < x.ndim:
        reps = (1,) * (x.ndim - len(reps)) + reps
    return Repeat.apply(x, reps=reps)


tile = repeat


def repeat_interleave(x: Tensor, repeats: int, dim: int) -> Tensor:
    d = norm_dim(dim, x.ndim)
    u = unsqueeze(x, d + 1)
    shape = list(u.shape)
    shape[d + 1] = repeats
    e = expand(u, tuple(shape))
    return reshape(e, x.shape[:d] + (x.shape[d] * repeats,) + x.shape[d + 1 :])


def tril(x: Tensor, diagonal: int = 0) -> Tensor:
    return Tri.apply(x, k=diagonal, upper=False)


def triu(x: Tensor, diagonal: int = 0) -> Tensor:
    return Tri.apply(x, k=diagonal, upper=True)


def diagonal(x: Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
    return Diagonal.apply(
        x, offset=offset, dim1=norm_dim(dim1, x.ndim), dim2=norm_dim(dim2, x.ndim)
    )


def diag_embed(v: Tensor) -> Tensor:
    """Turn the last dimension into the diagonal of a square matrix."""
    n = v.shape[-1]
    return DiagonalScatter.apply(v, shape=v.shape + (n,), offset=0, dim1=v.ndim - 1, dim2=v.ndim)
