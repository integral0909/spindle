"""Indexing, gather/scatter, sorting and the in-place view helper."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array
from spindle.autograd.function import Context, Function, hooks
from spindle.autograd.grad_mode import no_grad
from spindle.ops._util import as_tensor, norm_dim, unbroadcast


def normalize_key(key: Any) -> tuple[Any, ...]:
    """Convert an index key to a tuple of ints, slices, None, Ellipsis and arrays."""
    if not isinstance(key, tuple):
        key = (key,)
    out: list[Any] = []
    for k in key:
        if isinstance(k, Tensor):
            k = k._data
        elif isinstance(k, list):
            k = np.asarray(k)
        if isinstance(k, np.ndarray):
            if k.ndim == 0 and k.dtype.kind in "iu":
                k = int(k)
            elif k.dtype.kind not in "iub":
                raise IndexError(f"tensors used as indices must be integer or bool, not {k.dtype}")
        elif isinstance(k, np.integer):
            k = int(k)
        elif isinstance(k, bool):
            k = np.asarray(k)
        out.append(k)
    return tuple(out)


def is_basic(key: tuple[Any, ...]) -> bool:
    return all(isinstance(k, int | slice) or k is None or k is Ellipsis for k in key)


class Index(Function):
    """``x[key]``. Basic keys give views; advanced keys give copies."""

    is_view = True

    @staticmethod
    def forward(ctx: Context, x: Array, key: tuple[Any, ...] = ()) -> Array:
        ctx.in_shape = x.shape
        ctx.key = key
        return np.asarray(x[key])

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        zeros = Tensor._wrap(np.zeros(ctx.in_shape, dtype=g._data.dtype))
        return IndexAdd.apply(zeros, g, key=ctx.key)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Index.apply(t, key=ctx.key)


class IndexAdd(Function):
    """Out of place ``base[key] += values``; repeated indices accumulate."""

    @staticmethod
    def forward(ctx: Context, base: Array, values: Any, key: tuple[Any, ...] = ()) -> Array:
        ctx.key = key
        ctx.vshape = np.shape(values)
        out = base.copy()
        if is_basic(key):
            out[key] += values
        else:
            np.add.at(out, key, values)
        return np.asarray(out)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        gv = unbroadcast(Index.apply(g, key=ctx.key), ctx.vshape) if n[1] else None
        return (g if n[0] else None), gv

    @staticmethod
    def jvp(ctx: Context, out: Tensor, tb: Tensor | None, tv: Tensor | None) -> Tensor | None:
        if tb is None and tv is None:
            return None
        base = tb if tb is not None else Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
        if tv is None:
            return base
        return IndexAdd.apply(base, tv, key=ctx.key)


class IndexSet(Function):
    """Out of place ``base[key] = values``."""

    @staticmethod
    def forward(ctx: Context, base: Array, values: Any, key: tuple[Any, ...] = ()) -> Array:
        ctx.key = key
        ctx.vshape = np.shape(values)
        out = base.copy()
        out[key] = values
        return np.asarray(out)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        gb = IndexSet.apply(g, 0.0, key=ctx.key) if n[0] else None
        gv = unbroadcast(Index.apply(g, key=ctx.key), ctx.vshape) if n[1] else None
        return gb, gv

    @staticmethod
    def jvp(ctx: Context, out: Tensor, tb: Tensor | None, tv: Tensor | None) -> Tensor | None:
        if tb is None and tv is None:
            return None
        base = tb if tb is not None else Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
        return IndexSet.apply(base, tv if tv is not None else 0.0, key=ctx.key)


def _full_index(index: Array, dim: int) -> tuple[Array, ...]:
    grids = list(np.indices(index.shape, sparse=True))
    grids[dim] = index
    return tuple(grids)


class Gather(Function):
    """``out[i][j] = x[index[i][j]][j]`` along ``dim`` (take_along_axis)."""

    @staticmethod
    def forward(ctx: Context, x: Array, index: Array, dim: int = 0) -> Array:
        ctx.in_shape = x.shape
        ctx.dim = dim
        ctx.index = index
        return np.take_along_axis(x, index, axis=dim)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, None]:
        zeros = Tensor._wrap(np.zeros(ctx.in_shape, dtype=g._data.dtype))
        return ScatterAdd.apply(zeros, ctx.index, g, dim=ctx.dim), None

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None, ti: Any) -> Tensor | None:
        return None if t is None else Gather.apply(t, ctx.index, dim=ctx.dim)


class ScatterAdd(Function):
    """Out of place scatter-add of ``src`` into ``base`` along ``dim``."""

    @staticmethod
    def forward(ctx: Context, base: Array, index: Array, src: Any, dim: int = 0) -> Array:
        ctx.dim = dim
        ctx.index = index
        ctx.sshape = np.shape(src)
        out = base.copy()
        np.add.at(out, _full_index(index, dim), np.broadcast_to(src, index.shape))
        return np.asarray(out)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, None, Tensor | None]:
        n = ctx.needs_input_grad
        gs = unbroadcast(Gather.apply(g, ctx.index, dim=ctx.dim), ctx.sshape) if n[2] else None
        return (g if n[0] else None), None, gs

    @staticmethod
    def jvp(
        ctx: Context, out: Tensor, tb: Tensor | None, ti: Any, ts: Tensor | None
    ) -> Tensor | None:
        if tb is None and ts is None:
            return None
        base = tb if tb is not None else Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
        if ts is None:
            return base
        return ScatterAdd.apply(base, ctx.index, ts, dim=ctx.dim)


class Scatter(Function):
    """Out of place scatter (overwrite) of ``src`` into ``base`` along ``dim``."""

    @staticmethod
    def forward(ctx: Context, base: Array, index: Array, src: Any, dim: int = 0) -> Array:
        ctx.dim = dim
        ctx.index = index
        ctx.sshape = np.shape(src)
        out = base.copy()
        out[_full_index(index, dim)] = np.broadcast_to(src, index.shape)
        return np.asarray(out)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, None, Tensor | None]:
        n = ctx.needs_input_grad
        gb = Scatter.apply(g, ctx.index, 0.0, dim=ctx.dim) if n[0] else None
        gs = unbroadcast(Gather.apply(g, ctx.index, dim=ctx.dim), ctx.sshape) if n[2] else None
        return gb, None, gs

    @staticmethod
    def jvp(
        ctx: Context, out: Tensor, tb: Tensor | None, ti: Any, ts: Tensor | None
    ) -> Tensor | None:
        if tb is None and ts is None:
            return None
        base = tb if tb is not None else Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
        return Scatter.apply(base, ctx.index, ts if ts is not None else 0.0, dim=ctx.dim)


class Argsort(Function):
    """Stable argsort. Integer output, no gradient."""

    differentiable = False

    @staticmethod
    def forward(ctx: Context, x: Array, dim: int = -1, descending: bool = False) -> Array:
        if descending:
            # Stable descending order: sort the reversed array, then map back.
            rev = np.flip(x, axis=dim)
            idx = np.argsort(rev, axis=dim, kind="stable")
            idx = x.shape[dim] - 1 - np.flip(idx, axis=dim)
            return np.ascontiguousarray(idx).astype(np.int64)
        return np.argsort(x, axis=dim, kind="stable").astype(np.int64)


class CopySlices(Function):
    """Out of place version of writing ``value`` into a view of ``base``.

    Used to rebuild a base tensor's history after an in-place change to one of
    its views. ``view_fn`` maps the base to the view.
    """

    @staticmethod
    def forward(
        ctx: Context, base: Array, value: Any, view_fn: Callable[[Tensor], Tensor] | None = None
    ) -> Array:
        assert view_fn is not None
        ctx.view_fn = view_fn
        ctx.vshape = np.shape(value)
        out = base.copy()
        saved_tracer = hooks.tracer
        hooks.tracer = None
        try:
            with no_grad():
                region = view_fn(Tensor._wrap(out))
        finally:
            hooks.tracer = saved_tracer
        np.copyto(region._data, value, casting="unsafe")
        return np.asarray(out)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        gb = CopySlices.apply(g, 0.0, view_fn=ctx.view_fn) if n[0] else None
        gv = unbroadcast(ctx.view_fn(g), ctx.vshape) if n[1] else None
        return gb, gv


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def getitem(x: Tensor, key: Any) -> Tensor:
    return Index.apply(x, key=normalize_key(key))


def index_set(x: Tensor, key: Any, value: Any) -> Tensor:
    """Return a copy of ``x`` with ``x[key] = value``."""
    v = value if isinstance(value, Tensor | int | float) else Tensor(value)
    if isinstance(v, Tensor) and v.dtype != x.dtype:
        from spindle.ops.elementwise import cast

        v = cast(v, x.dtype)
    return IndexSet.apply(x, v, key=normalize_key(key))


def index_add(x: Tensor, key: Any, value: Any) -> Tensor:
    """Return a copy of ``x`` with ``value`` added at ``key`` (duplicates add up)."""
    return IndexAdd.apply(x, as_tensor(value, like=x), key=normalize_key(key))


def copy_slices(base: Tensor, value: Tensor, view_fn: Callable[[Tensor], Tensor]) -> Tensor:
    return CopySlices.apply(base, value, view_fn=view_fn)


def _index_arr(index: Any) -> Tensor:
    t = index if isinstance(index, Tensor) else Tensor(np.asarray(index))
    if t._data.dtype.kind not in "iu":
        raise TypeError("index must be an integer tensor")
    return t


def gather(x: Tensor, dim: int, index: Any) -> Tensor:
    idx = _index_arr(index)
    if idx.ndim != x.ndim:
        raise ValueError("index must have the same number of dimensions as the input")
    return Gather.apply(x, idx, dim=norm_dim(dim, x.ndim))


take_along_dim = gather


def scatter(x: Tensor, dim: int, index: Any, src: Any) -> Tensor:
    s = src if isinstance(src, Tensor | int | float) else Tensor(src)
    return Scatter.apply(x, _index_arr(index), s, dim=norm_dim(dim, x.ndim))


def scatter_add(x: Tensor, dim: int, index: Any, src: Any) -> Tensor:
    return ScatterAdd.apply(x, _index_arr(index), as_tensor(src, like=x), dim=norm_dim(dim, x.ndim))


def index_select(x: Tensor, dim: int, index: Any) -> Tensor:
    d = norm_dim(dim, x.ndim)
    idx = _index_arr(index)
    if idx.ndim != 1:
        raise ValueError("index_select expects a 1-D index")
    return Index.apply(x, key=(slice(None),) * d + (idx._data,))


def masked_fill(x: Tensor, mask: Any, value: Any) -> Tensor:
    from spindle.ops.elementwise import where

    return where(mask, value, x)


def argsort(x: Tensor, dim: int = -1, descending: bool = False) -> Tensor:
    return Argsort.apply(x, dim=norm_dim(dim, x.ndim), descending=descending)


def sort(x: Tensor, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]:
    """Return (values, indices). Values are differentiable through gather."""
    d = norm_dim(dim, x.ndim)
    idx = argsort(x, d, descending)
    return Gather.apply(x, idx, dim=d), idx


def topk(
    x: Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True
) -> tuple[Tensor, Tensor]:
    """Return the ``k`` largest (or smallest) values and their indices."""
    d = norm_dim(dim, x.ndim)
    if not 0 <= k <= x.shape[d]:
        raise ValueError(f"k={k} out of range for dimension of size {x.shape[d]}")
    order = argsort(x, d, descending=largest)
    key = (slice(None),) * d + (slice(0, k),)
    idx = getitem(order, key)
    return Gather.apply(x, idx, dim=d), idx


def nonzero(x: Tensor) -> Tensor:
    """Indices of non-zero elements, shape (count, ndim)."""
    return Tensor._wrap(np.argwhere(x._data).astype(np.int64))


def one_hot(index: Any, num_classes: int = -1) -> Tensor:
    idx = _index_arr(index)._data
    n = int(idx.max()) + 1 if num_classes < 0 else num_classes
    out = np.zeros(idx.shape + (n,), dtype=np.int64)
    np.put_along_axis(out, idx[..., None], 1, axis=-1)
    return Tensor._wrap(out)
