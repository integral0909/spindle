"""Reductions and scans."""

from __future__ import annotations

import builtins
from typing import Any

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor
from spindle._typing import Array, Shape
from spindle.autograd.function import Context, Function
from spindle.ops._util import norm_dim, norm_dims


def _keep_shape(shape: Shape, dims: tuple[int, ...]) -> Shape:
    return tuple(1 if i in dims else s for i, s in enumerate(shape))


def _restore(g: Tensor, shape: Shape, dims: tuple[int, ...], keepdim: bool) -> Tensor:
    """Reshape a reduced gradient so it broadcasts against the input."""
    from spindle.ops.shape import reshape

    if not keepdim:
        g = reshape(g, _keep_shape(shape, dims))
    return g


class Sum(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = (), keepdim: bool = False) -> Array:
        ctx.shape, ctx.dims, ctx.keepdim = x.shape, dims, keepdim
        if x.dtype == np.bool_:
            x = x.astype(np.int64)
        return np.asarray(np.sum(x, axis=dims, keepdims=keepdim))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import expand

        return expand(_restore(g, ctx.shape, ctx.dims, ctx.keepdim), ctx.shape)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Sum.apply(t, dims=ctx.dims, keepdim=ctx.keepdim)


class Prod(Function):
    """Product. The gradient formula divides by the input, so zeros give nan."""

    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = (), keepdim: bool = False) -> Array:
        ctx.shape, ctx.dims, ctx.keepdim = x.shape, dims, keepdim
        ctx.save_inputs(0)
        ctx.save_output()
        return np.asarray(np.prod(x, axis=dims, keepdims=keepdim))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        (x,) = ctx.saved_inputs
        out = _restore(ctx.saved_output, ctx.shape, ctx.dims, ctx.keepdim)
        gk = _restore(g, ctx.shape, ctx.dims, ctx.keepdim)
        return gk * out / x


class _Extreme(Function):
    """amax/amin. Ties share the gradient evenly."""

    np_fn: Any = None

    @classmethod
    def forward(
        cls, ctx: Context, x: Array, dims: tuple[int, ...] = (), keepdim: bool = False
    ) -> Array:
        ctx.shape, ctx.dims, ctx.keepdim = x.shape, dims, keepdim
        ctx.save_inputs(0)
        ctx.save_output()
        return np.asarray(cls.np_fn(x, axis=dims, keepdims=keepdim))

    @staticmethod
    def _weights(ctx: Context, x: Tensor, out: Tensor) -> Tensor:
        from spindle.ops.elementwise import cast

        ok = _restore(out, ctx.shape, ctx.dims, ctx.keepdim)
        mask = cast(x == ok.detach(), x.dtype)
        count = Sum.apply(mask, dims=ctx.dims, keepdim=True)
        return mask / count

    @classmethod
    def backward(cls, ctx: Context, g: Tensor) -> Tensor:
        (x,) = ctx.saved_inputs
        w = _Extreme._weights(ctx, x, ctx.saved_output)
        return _restore(g, ctx.shape, ctx.dims, ctx.keepdim) * w

    @classmethod
    def jvp(cls, ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        w = _Extreme._weights(ctx, ctx.inputs[0], out)
        return Sum.apply(t * w, dims=ctx.dims, keepdim=ctx.keepdim)


class Amax(_Extreme):
    np_fn = np.max


class Amin(_Extreme):
    np_fn = np.min


class Logsumexp(Function):
    """log(sum(exp(x))) computed with the max subtracted first."""

    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = (), keepdim: bool = False) -> Array:
        ctx.shape, ctx.dims, ctx.keepdim = x.shape, dims, keepdim
        ctx.save_inputs(0)
        ctx.save_output()
        with np.errstate(divide="ignore"):
            if x.size == 0:
                return np.asarray(np.log(np.sum(np.exp(x), axis=dims, keepdims=keepdim)))
            m = np.max(x, axis=dims, keepdims=True)
            m = np.where(np.isfinite(m), m, 0.0).astype(x.dtype, copy=False)
            s = np.sum(np.exp(x - m), axis=dims, keepdims=True)
            out = np.log(s) + m
        if not keepdim:
            out = np.squeeze(out, axis=dims)
        return np.asarray(out, dtype=x.dtype)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.elementwise import exp

        (x,) = ctx.saved_inputs
        out = _restore(ctx.saved_output, ctx.shape, ctx.dims, ctx.keepdim)
        return _restore(g, ctx.shape, ctx.dims, ctx.keepdim) * exp(x - out)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        from spindle.ops.elementwise import exp

        if t is None:
            return None
        w = exp(ctx.inputs[0] - _restore(out, ctx.shape, ctx.dims, ctx.keepdim))
        return Sum.apply(t * w, dims=ctx.dims, keepdim=ctx.keepdim)


class Cumsum(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, dim: int = 0) -> Array:
        ctx.dim = dim
        return np.cumsum(x, axis=dim)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import flip

        d = ctx.dim
        return flip(Cumsum.apply(flip(g, (d,)), dim=d), (d,))

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else Cumsum.apply(t, dim=ctx.dim)


class Cumprod(Function):
    """Cumulative product. The gradient formula divides by the input."""

    @staticmethod
    def forward(ctx: Context, x: Array, dim: int = 0) -> Array:
        ctx.dim = dim
        ctx.save_inputs(0)
        ctx.save_output()
        return np.cumprod(x, axis=dim)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.shape import flip

        (x,) = ctx.saved_inputs
        out = ctx.saved_output
        d = ctx.dim
        rev = flip(Cumsum.apply(flip(g * out, (d,)), dim=d), (d,))
        return rev / x


class ArgExtreme(Function):
    """argmax / argmin. Integer output, no gradient."""

    differentiable = False

    @staticmethod
    def forward(
        ctx: Context, x: Array, dim: int | None = None, keepdim: bool = False, largest: bool = True
    ) -> Array:
        fn = np.argmax if largest else np.argmin
        if dim is None:
            return np.asarray(fn(x))
        r = fn(x, axis=dim)
        if keepdim:
            r = np.expand_dims(r, dim)
        return np.asarray(r, dtype=np.int64)


class Logical(Function):
    """all / any / count_nonzero. Not differentiable."""

    differentiable = False

    @staticmethod
    def forward(ctx: Context, x: Array, dims: tuple[int, ...] = (), op: str = "all") -> Array:
        if op == "all":
            return np.asarray(np.all(x, axis=dims))
        if op == "any":
            return np.asarray(np.any(x, axis=dims))
        return np.asarray(np.count_nonzero(x, axis=dims), dtype=np.int64)


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def sum(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    return Sum.apply(x, dims=norm_dims(dim, x.ndim), keepdim=keepdim)


def mean(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    dims = norm_dims(dim, x.ndim)
    n = 1
    for d in dims:
        n *= x.shape[d]
    s = Sum.apply(x, dims=dims, keepdim=keepdim)
    if not x.dtype.is_floating:
        from spindle.ops.elementwise import cast

        s = cast(s, _dtype.get_default_dtype())
    return s / builtins.max(n, 1) if n > 0 else s * float("nan")


def prod(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    return Prod.apply(x, dims=norm_dims(dim, x.ndim), keepdim=keepdim)


def amax(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    return Amax.apply(x, dims=norm_dims(dim, x.ndim), keepdim=keepdim)


def amin(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    return Amin.apply(x, dims=norm_dims(dim, x.ndim), keepdim=keepdim)


def var(x: Tensor, dim: Any = None, keepdim: bool = False, correction: int = 1) -> Tensor:
    """Variance with ``correction`` subtracted from the count (1 = unbiased)."""
    dims = norm_dims(dim, x.ndim)
    n = 1
    for d in dims:
        n *= x.shape[d]
    mu = mean(x, dims, keepdim=True)
    diff = x - mu
    s = sum(diff * diff, dims, keepdim=keepdim)
    return s / builtins.max(n - correction, 0)


def std(x: Tensor, dim: Any = None, keepdim: bool = False, correction: int = 1) -> Tensor:
    from spindle.ops.elementwise import sqrt

    return sqrt(var(x, dim, keepdim, correction))


def logsumexp(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    return Logsumexp.apply(x, dims=norm_dims(dim, x.ndim), keepdim=keepdim)


def norm(x: Tensor, p: Any = 2, dim: Any = None, keepdim: bool = False) -> Tensor:
    """Vector p-norm over ``dim`` (all elements by default)."""
    from spindle.ops.elementwise import abs as _abs
    from spindle.ops.elementwise import pow as _pow
    from spindle.ops.elementwise import sqrt

    if p == 2 or p == "fro":
        return sqrt(sum(x * x, dim, keepdim))
    if p == 1:
        return sum(_abs(x), dim, keepdim)
    if p == float("inf"):
        return amax(_abs(x), dim, keepdim)
    if p == float("-inf"):
        return amin(_abs(x), dim, keepdim)
    if p == 0:
        from spindle.ops.elementwise import cast

        return sum(cast(x != 0, x.dtype), dim, keepdim)
    return _pow(sum(_pow(_abs(x), p), dim, keepdim), 1.0 / p)


def cumsum(x: Tensor, dim: int) -> Tensor:
    return Cumsum.apply(x, dim=norm_dim(dim, x.ndim))


def cumprod(x: Tensor, dim: int) -> Tensor:
    return Cumprod.apply(x, dim=norm_dim(dim, x.ndim))


def argmax(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:
    d = None if dim is None else norm_dim(dim, x.ndim)
    return ArgExtreme.apply(x, dim=d, keepdim=keepdim, largest=True)


def argmin(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:
    d = None if dim is None else norm_dim(dim, x.ndim)
    return ArgExtreme.apply(x, dim=d, keepdim=keepdim, largest=False)


def max(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Any:
    """Without ``dim``: the maximum value. With ``dim``: (values, indices)."""
    if dim is None:
        return amax(x)
    from spindle.ops.indexing import gather
    from spindle.ops.shape import squeeze

    d = norm_dim(dim, x.ndim)
    idx = argmax(x, d, keepdim=True)
    vals = gather(x, d, idx)
    if not keepdim:
        vals = squeeze(vals, d)
        idx = squeeze(idx, d)
    return vals, idx


def min(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Any:
    """Without ``dim``: the minimum value. With ``dim``: (values, indices)."""
    if dim is None:
        return amin(x)
    from spindle.ops.indexing import gather
    from spindle.ops.shape import squeeze

    d = norm_dim(dim, x.ndim)
    idx = argmin(x, d, keepdim=True)
    vals = gather(x, d, idx)
    if not keepdim:
        vals = squeeze(vals, d)
        idx = squeeze(idx, d)
    return vals, idx


def all(x: Tensor, dim: Any = None) -> Tensor:
    return Logical.apply(x, dims=norm_dims(dim, x.ndim), op="all")


def any(x: Tensor, dim: Any = None) -> Tensor:
    return Logical.apply(x, dims=norm_dims(dim, x.ndim), op="any")


def count_nonzero(x: Tensor, dim: Any = None) -> Tensor:
    return Logical.apply(x, dims=norm_dims(dim, x.ndim), op="count")
