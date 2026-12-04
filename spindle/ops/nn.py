"""Neural network primitives: softmax, sliding windows, convolution, pooling, norms."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import as_strided

from spindle._tensor import Tensor
from spindle._typing import Array, Shape
from spindle.autograd.function import Context, Function
from spindle.autograd.grad_mode import no_grad
from spindle.ops._util import norm_dim


class Softmax(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, dim: int = -1) -> Array:
        ctx.dim = dim
        ctx.save_output()
        m = np.max(x, axis=dim, keepdims=True) if x.size else 0.0
        e = np.exp(x - m)
        return np.asarray(e / np.sum(e, axis=dim, keepdims=True), dtype=x.dtype)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.reduction import sum as _sum

        y = ctx.saved_output
        return y * (g - _sum(g * y, ctx.dim, keepdim=True))

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        from spindle.ops.reduction import sum as _sum

        if t is None:
            return None
        return out * (t - _sum(t * out, ctx.dim, keepdim=True))


class LogSoftmax(Function):
    @staticmethod
    def forward(ctx: Context, x: Array, dim: int = -1) -> Array:
        ctx.dim = dim
        ctx.save_output()
        m = np.max(x, axis=dim, keepdims=True) if x.size else 0.0
        s = x - m
        return np.asarray(s - np.log(np.sum(np.exp(s), axis=dim, keepdims=True)), dtype=x.dtype)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        from spindle.ops.elementwise import exp
        from spindle.ops.reduction import sum as _sum

        y = ctx.saved_output
        return g - exp(y) * _sum(g, ctx.dim, keepdim=True)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        from spindle.ops.elementwise import exp
        from spindle.ops.reduction import sum as _sum

        if t is None:
            return None
        return t - _sum(exp(out) * t, ctx.dim, keepdim=True)


def _out_size(n: int, k: int, s: int, d: int) -> int:
    return (n - d * (k - 1) - 1) // s + 1


class Unfold(Function):
    """Extract sliding windows (im2col).

    Input ``(N, C, *S)`` gives ``(N, C, *K, *O)`` where ``K`` is the kernel
    size and ``O`` the number of window positions per spatial dimension.
    Padding is applied separately.
    """

    @staticmethod
    def forward(
        ctx: Context, x: Array, kernel: Shape = (), stride: Shape = (), dilation: Shape = ()
    ) -> Array:
        nsp = len(kernel)
        spatial = x.shape[2:]
        outs = tuple(_out_size(n, k, s, d) for n, k, s, d in zip(spatial, kernel, stride, dilation))
        if any(o <= 0 for o in outs):
            raise ValueError(f"kernel {kernel} does not fit input of spatial size {spatial}")
        ctx.args = (spatial, kernel, stride, dilation)
        st = x.strides
        sp_st = st[2:]
        shape = x.shape[:2] + tuple(kernel) + outs
        strides = (
            st[:2]
            + tuple(s * d for s, d in zip(sp_st, dilation))
            + tuple(s * k for s, k in zip(sp_st, stride))
        )
        assert len(shape) == 2 + 2 * nsp
        return np.ascontiguousarray(as_strided(x, shape=shape, strides=strides, writeable=False))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        spatial, kernel, stride, dilation = ctx.args
        return Fold.apply(g, spatial=spatial, kernel=kernel, stride=stride, dilation=dilation)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        _, kernel, stride, dilation = ctx.args
        return Unfold.apply(t, kernel=kernel, stride=stride, dilation=dilation)


class Fold(Function):
    """Sum sliding windows back into an image (col2im). Adjoint of Unfold."""

    @staticmethod
    def forward(
        ctx: Context,
        cols: Array,
        spatial: Shape = (),
        kernel: Shape = (),
        stride: Shape = (),
        dilation: Shape = (),
    ) -> Array:
        ctx.args = (spatial, kernel, stride, dilation)
        nsp = len(kernel)
        outs = cols.shape[2 + nsp :]
        out = np.zeros(cols.shape[:2] + tuple(spatial), dtype=cols.dtype)
        for kpos in itertools.product(*[range(k) for k in kernel]):
            key = (slice(None), slice(None)) + tuple(
                slice(kp * d, kp * d + s * (o - 1) + 1, s)
                for kp, d, s, o in zip(kpos, dilation, stride, outs)
            )
            out[key] += cols[(slice(None), slice(None)) + kpos]
        return out

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        _, kernel, stride, dilation = ctx.args
        return Unfold.apply(g, kernel=kernel, stride=stride, dilation=dilation)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        spatial, kernel, stride, dilation = ctx.args
        return Fold.apply(t, spatial=spatial, kernel=kernel, stride=stride, dilation=dilation)


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    return Softmax.apply(x, dim=norm_dim(dim, x.ndim))


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    return LogSoftmax.apply(x, dim=norm_dim(dim, x.ndim))


def _tuple(v: Any, n: int, name: str) -> tuple[int, ...]:
    if isinstance(v, int):
        return (v,) * n
    t = tuple(int(i) for i in v)
    if len(t) != n:
        raise ValueError(f"{name} must have {n} entries, got {t}")
    return t


def unfold(
    x: Tensor,
    kernel_size: Any,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    pad_value: float = 0.0,
) -> Tensor:
    """Sliding windows of an ``(N, C, *S)`` tensor as ``(N, C, *K, *O)``."""
    from spindle.ops.shape import pad as _pad

    nsp = x.ndim - 2
    k = _tuple(kernel_size, nsp, "kernel_size")
    s = _tuple(stride, nsp, "stride")
    p = _tuple(padding, nsp, "padding")
    d = _tuple(dilation, nsp, "dilation")
    if any(p):
        flat: list[int] = []
        for pi in reversed(p):
            flat.extend([pi, pi])
        x = _pad(x, flat, value=pad_value)
    return Unfold.apply(x, kernel=k, stride=s, dilation=d)


def _conv(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: Any,
    padding: Any,
    dilation: Any,
    groups: int,
) -> Tensor:
    from spindle.ops.linalg import einsum
    from spindle.ops.shape import reshape

    nsp = weight.ndim - 2
    if x.ndim != nsp + 2:
        raise ValueError(f"expected a {nsp + 2}-D input, got shape {x.shape}")
    n, cin = x.shape[:2]
    cout, cin_g = weight.shape[:2]
    if cin % groups or cout % groups or cin // groups != cin_g:
        raise ValueError(
            f"channels do not match: input {cin}, weight {tuple(weight.shape)}, groups {groups}"
        )
    if isinstance(padding, str):
        if padding == "valid":
            padding = 0
        elif padding == "same":
            dd = _tuple(dilation, nsp, "dilation")
            if any(v != 1 for v in _tuple(stride, nsp, "stride")):
                raise ValueError("padding='same' needs stride 1")
            tot = [di * (ki - 1) for di, ki in zip(dd, weight.shape[2:])]
            if any(t % 2 for t in tot):
                raise ValueError("padding='same' with an even kernel is not supported")
            padding = tuple(t // 2 for t in tot)
        else:
            raise ValueError(f"unknown padding mode {padding!r}")
    cols = unfold(x, weight.shape[2:], stride, padding, dilation)
    outs = cols.shape[2 + nsp :]
    sp = "xyz"[:nsp]
    kk = "uvw"[:nsp]
    cols = reshape(cols, (n, groups, cin_g) + cols.shape[2:])
    w = reshape(weight, (groups, cout // groups, cin_g) + weight.shape[2:])
    out = einsum(f"ngc{kk}{sp},goc{kk}->ngo{sp}", cols, w)
    out = reshape(out, (n, cout) + tuple(outs))
    if bias is not None:
        out = out + reshape(bias, (1, cout) + (1,) * nsp)
    return out


def conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
) -> Tensor:
    """1-D convolution (cross-correlation) of ``(N, C, L)`` input."""
    return _conv(x, weight, bias, stride, padding, dilation, groups)


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
) -> Tensor:
    """2-D convolution (cross-correlation) of ``(N, C, H, W)`` input."""
    return _conv(x, weight, bias, stride, padding, dilation, groups)


def _pool(
    x: Tensor, nsp: int, kernel_size: Any, stride: Any, padding: Any, dilation: Any, mode: str
) -> Tensor:
    from spindle.ops.reduction import amax, mean

    k = _tuple(kernel_size, nsp, "kernel_size")
    s = k if stride is None else _tuple(stride, nsp, "stride")
    pad_value = -math.inf if mode == "max" else 0.0
    cols = unfold(x, k, s, padding, dilation, pad_value=pad_value)
    axes = tuple(range(2, 2 + nsp))
    if mode == "max":
        return amax(cols, axes)
    return mean(cols, axes)


def max_pool1d(
    x: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0, dilation: Any = 1
) -> Tensor:
    return _pool(x, 1, kernel_size, stride, padding, dilation, "max")


def max_pool2d(
    x: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0, dilation: Any = 1
) -> Tensor:
    return _pool(x, 2, kernel_size, stride, padding, dilation, "max")


def avg_pool1d(x: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0) -> Tensor:
    return _pool(x, 1, kernel_size, stride, padding, 1, "avg")


def avg_pool2d(x: Tensor, kernel_size: Any, stride: Any = None, padding: Any = 0) -> Tensor:
    return _pool(x, 2, kernel_size, stride, padding, 1, "avg")


def adaptive_avg_pool2d(x: Tensor, output_size: Any) -> Tensor:
    """Average over adaptive windows so the output is ``output_size``."""
    from spindle.ops.reduction import mean
    from spindle.ops.shape import narrow, stack

    oh, ow = _tuple(output_size, 2, "output_size")
    h, w = x.shape[-2:]
    if h % oh == 0 and w % ow == 0:
        return avg_pool2d(x, (h // oh, w // ow))
    rows = []
    for i in range(oh):
        h0, h1 = (i * h) // oh, -(-((i + 1) * h) // oh)
        cols = []
        for j in range(ow):
            w0, w1 = (j * w) // ow, -(-((j + 1) * w) // ow)
            region = narrow(narrow(x, -2, h0, h1 - h0), -1, w0, w1 - w0)
            cols.append(mean(region, (-2, -1)))
        rows.append(stack(cols, -1))
    return stack(rows, -2)


def layer_norm(
    x: Tensor,
    normalized_shape: Sequence[int],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    from spindle.ops.elementwise import rsqrt
    from spindle.ops.reduction import mean

    nd = len(tuple(normalized_shape))
    if tuple(x.shape[-nd:]) != tuple(normalized_shape):
        raise ValueError(f"input shape {x.shape} does not end with {tuple(normalized_shape)}")
    dims = tuple(range(x.ndim - nd, x.ndim))
    mu = mean(x, dims, keepdim=True)
    xc = x - mu
    var = mean(xc * xc, dims, keepdim=True)
    out = xc * rsqrt(var + eps)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def batch_norm(
    x: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Batch norm over all dimensions except the channel dimension (dim 1)."""
    from spindle.ops.elementwise import rsqrt
    from spindle.ops.reduction import mean
    from spindle.ops.shape import reshape

    c = x.shape[1]
    dims = (0,) + tuple(range(2, x.ndim))
    bshape = (1, c) + (1,) * (x.ndim - 2)
    if training:
        mu = mean(x, dims, keepdim=True)
        xc = x - mu
        var = mean(xc * xc, dims, keepdim=True)
        if running_mean is not None and running_var is not None:
            n = x.numel() // c
            with no_grad():
                unbiased = reshape(var, (c,)).detach() * (n / max(n - 1, 1))
                running_mean.mul_(1 - momentum).add_(reshape(mu, (c,)).detach() * momentum)
                running_var.mul_(1 - momentum).add_(unbiased * momentum)
    else:
        if running_mean is None or running_var is None:
            raise ValueError("running statistics are required in eval mode")
        mu = reshape(running_mean, bshape)
        xc = x - mu
        var = reshape(running_var, bshape)
    out = xc * rsqrt(var + eps)
    if weight is not None:
        out = out * reshape(weight, bshape)
    if bias is not None:
        out = out + reshape(bias, bshape)
    return out


def group_norm(
    x: Tensor,
    num_groups: int,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    from spindle.ops.elementwise import rsqrt
    from spindle.ops.reduction import mean
    from spindle.ops.shape import reshape

    n, c = x.shape[:2]
    if c % num_groups:
        raise ValueError("channels must be divisible by num_groups")
    g = reshape(x, (n, num_groups, -1))
    mu = mean(g, 2, keepdim=True)
    gc = g - mu
    var = mean(gc * gc, 2, keepdim=True)
    out = reshape(gc * rsqrt(var + eps), x.shape)
    bshape = (1, c) + (1,) * (x.ndim - 2)
    if weight is not None:
        out = out * reshape(weight, bshape)
    if bias is not None:
        out = out + reshape(bias, bshape)
    return out
