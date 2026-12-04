"""Elementwise operations with numpy broadcasting."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor
from spindle._typing import Array
from spindle.autograd.function import Context, Function
from spindle.ops._util import add_opt, as_tensor, expand_to, shape_of, unbroadcast

_LN2 = math.log(2.0)
_LN10 = math.log(10.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SELU_ALPHA = 1.6732632423543772
_SELU_SCALE = 1.0507009873554805

_ERF_TAYLOR = [(-1.0) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(48)]


def _erf_np(x: Array) -> Array:
    """Vectorised erf accurate to about 1e-15.

    |x| <= 2 uses the Taylor series; larger |x| uses the continued fraction
    for erfc evaluated from a fixed depth.
    """
    out_dtype = x.dtype if x.dtype.kind == "f" else np.dtype(np.float64)
    z = np.asarray(x, dtype=np.float64)
    a = np.abs(z)
    res = np.empty_like(z)
    small = a <= 2.0
    if np.any(small):
        xs = z[small]
        x2 = xs * xs
        acc = np.full_like(xs, _ERF_TAYLOR[-1])
        for c in reversed(_ERF_TAYLOR[:-1]):
            acc = acc * x2 + c
        res[small] = (2.0 / math.sqrt(math.pi)) * xs * acc
    big = ~small
    if np.any(big):
        xb = a[big]
        t = xb.copy()
        for k in range(80, 0, -1):
            t = xb + (k / 2.0) / t
        erfc = np.exp(-xb * xb) / (math.sqrt(math.pi) * t)
        res[big] = np.sign(z[big]) * (1.0 - erfc)
    return res.astype(out_dtype, copy=False)


def _sigmoid_np(x: Array) -> Array:
    # exp(-|x|) never overflows, so both branches are stable.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)).astype(x.dtype, copy=False)


# ----------------------------------------------------------------------------
# Unary ops
# ----------------------------------------------------------------------------


class _Unary(Function):
    """Elementwise unary op defined by a numpy kernel and a derivative."""

    elementwise = True
    uses_input: ClassVar[bool] = True
    uses_output: ClassVar[bool] = False

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        raise NotImplementedError

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        raise NotImplementedError

    @classmethod
    def forward(cls, ctx: Context, x: Array, **kw: Any) -> Array:
        ctx.kw = kw
        if cls.uses_input:
            ctx.save_inputs(0)
        if cls.uses_output:
            ctx.save_output()
        return cls.compute(x, **kw)

    @classmethod
    def backward(cls, ctx: Context, g: Tensor) -> Tensor:
        x = ctx.saved_inputs[0] if cls.uses_input else g
        out = ctx.saved_output if cls.uses_output else g
        return g * cls.derivative(x, out, **ctx.kw)

    @classmethod
    def jvp(cls, ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        return t * cls.derivative(ctx.inputs[0], out, **ctx.kw)


class Neg(_Unary):
    ufunc = np.negative
    uses_input = False

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.negative(x)

    @classmethod
    def backward(cls, ctx: Context, g: Tensor) -> Tensor:
        return -g

    @classmethod
    def jvp(cls, ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else -t


class Abs(_Unary):
    ufunc = np.absolute

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.abs(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return sign(x)


class Exp(_Unary):
    ufunc = np.exp
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.exp(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return out


class Exp2(_Unary):
    ufunc = np.exp2
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.exp2(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return out * _LN2


class Expm1(_Unary):
    ufunc = np.expm1
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.expm1(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return out + 1.0


class Log(_Unary):
    ufunc = np.log

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.log(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(x)


class Log2(_Unary):
    ufunc = np.log2

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.log2(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(x * _LN2)


class Log10(_Unary):
    ufunc = np.log10

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.log10(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(x * _LN10)


class Log1p(_Unary):
    ufunc = np.log1p

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.log1p(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(x + 1.0)


class Sqrt(_Unary):
    ufunc = np.sqrt
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.sqrt(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return 0.5 / out


class Rsqrt(_Unary):
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(1.0 / np.sqrt(x), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return -0.5 * out * out * out


class Square(_Unary):
    ufunc = np.square

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.square(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return 2.0 * x


class Reciprocal(_Unary):
    ufunc = np.reciprocal
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        if x.dtype.kind != "f":
            x = x.astype(_dtype.get_default_dtype().np_dtype)
        return np.reciprocal(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return -(out * out)


class Sin(_Unary):
    ufunc = np.sin

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.sin(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return cos(x)


class Cos(_Unary):
    ufunc = np.cos

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.cos(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return -sin(x)


class Tan(_Unary):
    ufunc = np.tan
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.tan(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return 1.0 + out * out


class Asin(_Unary):
    ufunc = np.arcsin

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arcsin(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return rsqrt(1.0 - x * x)


class Acos(_Unary):
    ufunc = np.arccos

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arccos(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return -rsqrt(1.0 - x * x)


class Atan(_Unary):
    ufunc = np.arctan

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arctan(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(1.0 + x * x)


class Sinh(_Unary):
    ufunc = np.sinh

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.sinh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return cosh(x)


class Cosh(_Unary):
    ufunc = np.cosh

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.cosh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return sinh(x)


class Tanh(_Unary):
    ufunc = np.tanh
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.tanh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return 1.0 - out * out


class Asinh(_Unary):
    ufunc = np.arcsinh

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arcsinh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return rsqrt(x * x + 1.0)


class Acosh(_Unary):
    ufunc = np.arccosh

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arccosh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return rsqrt(x * x - 1.0)


class Atanh(_Unary):
    ufunc = np.arctanh

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.arctanh(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return reciprocal(1.0 - x * x)


class Sigmoid(_Unary):
    uses_input = False
    uses_output = True

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return _sigmoid_np(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return out * (1.0 - out)


class LogSigmoid(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(-np.logaddexp(0.0, -x), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return sigmoid(-x)


class Softplus(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        beta = kw.get("beta", 1.0)
        return np.asarray(np.logaddexp(0.0, beta * x) / beta, dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return sigmoid(x * kw.get("beta", 1.0))


class Relu(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.maximum(x, 0).astype(x.dtype, copy=False)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return cast(x > 0, x.dtype)


class LeakyRelu(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        slope: float = kw.get("negative_slope", 0.01)
        return np.where(x > 0, x, x * slope).astype(x.dtype, copy=False)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        slope: float = kw.get("negative_slope", 0.01)
        pos = cast(x > 0, x.dtype)
        return pos + (1.0 - pos) * slope


class Elu(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        alpha = kw.get("alpha", 1.0)
        return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0))).astype(x.dtype, copy=False)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        alpha: float = kw.get("alpha", 1.0)
        pos = cast(x > 0, x.dtype)
        return pos + (1.0 - pos) * alpha * exp(minimum(x, 0.0))


class Selu(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        neg = _SELU_ALPHA * np.expm1(np.minimum(x, 0))
        return (_SELU_SCALE * np.where(x > 0, x, neg)).astype(x.dtype, copy=False)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        pos = cast(x > 0, x.dtype)
        return _SELU_SCALE * (pos + (1.0 - pos) * _SELU_ALPHA * exp(minimum(x, 0.0)))


class Gelu(_Unary):
    """Gaussian error linear unit; ``approximate`` is ``"none"`` or ``"tanh"``."""

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        if kw.get("approximate", "none") == "tanh":
            inner = _SQRT_2_OVER_PI * (x + 0.044715 * x**3)
            return np.asarray(0.5 * x * (1.0 + np.tanh(inner)), dtype=x.dtype)
        return np.asarray(0.5 * x * (1.0 + _erf_np(x * _INV_SQRT_2)), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        if kw.get("approximate", "none") == "tanh":
            inner = _SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)
            th = tanh(inner)
            dinner = _SQRT_2_OVER_PI * (1.0 + 3 * 0.044715 * x * x)
            return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * dinner
        cdf = 0.5 * (1.0 + erf(x * _INV_SQRT_2))
        pdf = _INV_SQRT_2PI * exp(-0.5 * x * x)
        return cdf + x * pdf


class Silu(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(x * _sigmoid_np(x), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        s = sigmoid(x)
        return s * (1.0 + x * (1.0 - s))


class Mish(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(x * np.tanh(np.logaddexp(0.0, x)), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        t = tanh(softplus(x))
        return t + x * sigmoid(x) * (1.0 - t * t)


class Hardtanh(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.clip(x, kw.get("min_val", -1.0), kw.get("max_val", 1.0)).astype(x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        lo, hi = kw.get("min_val", -1.0), kw.get("max_val", 1.0)
        return cast((x > lo) & (x < hi), x.dtype)


class Hardsigmoid(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.clip(x / 6.0 + 0.5, 0.0, 1.0).astype(x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return cast((x > -3.0) & (x < 3.0), x.dtype) / 6.0


class Hardswish(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        mid = cast((x > -3.0) & (x < 3.0), x.dtype)
        hi = cast(x >= 3.0, x.dtype)
        return mid * (2.0 * x + 3.0) / 6.0 + hi


class Softsign(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(x / (1.0 + np.abs(x)), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        d = 1.0 + abs(x)
        return reciprocal(d * d)


class Erf(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return _erf_np(x)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return (2.0 / math.sqrt(math.pi)) * exp(-(x * x))


class Erfc(_Unary):
    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.asarray(1.0 - _erf_np(x), dtype=x.dtype)

    @classmethod
    def derivative(cls, x: Tensor, out: Tensor, **kw: Any) -> Tensor:
        return (-2.0 / math.sqrt(math.pi)) * exp(-(x * x))


class _ZeroGrad(_Unary):
    """Piecewise constant ops: the gradient is zero almost everywhere."""

    uses_input = False

    @classmethod
    def backward(cls, ctx: Context, g: Tensor) -> Tensor:
        return g * 0.0

    @classmethod
    def jvp(cls, ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return None if t is None else t * 0.0


class Sign(_ZeroGrad):
    ufunc = np.sign

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.sign(x)


class Floor(_ZeroGrad):
    ufunc = np.floor

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.floor(x)


class Ceil(_ZeroGrad):
    ufunc = np.ceil

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.ceil(x)


class Round(_ZeroGrad):
    ufunc = np.rint

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.rint(x)


class Trunc(_ZeroGrad):
    ufunc = np.trunc

    @classmethod
    def compute(cls, x: Array, **kw: Any) -> Array:
        return np.trunc(x)


# ----------------------------------------------------------------------------
# Identity-like ops
# ----------------------------------------------------------------------------


class Cast(Function):
    """Change dtype. Gradients are cast back to the input dtype."""

    elementwise = True

    @staticmethod
    def forward(ctx: Context, x: Array, dtype: Any = None) -> Array:
        ctx.in_dtype = x.dtype
        return x.astype(dtype)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor | None:
        if ctx.in_dtype.kind != "f":
            return None
        return cast(g, _dtype.from_numpy_dtype(ctx.in_dtype))

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None, *rest: Any) -> Tensor | None:
        return None if t is None else cast(t, out.dtype)


class Clone(Function):
    elementwise = True

    @staticmethod
    def forward(ctx: Context, x: Array) -> Array:
        return np.asarray(x.copy())

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        return g

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return t


class Alias(Function):
    """Identity that returns a new tensor object sharing the same storage."""

    is_view = True

    @staticmethod
    def forward(ctx: Context, x: Array) -> Array:
        return np.asarray(x.view())

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        return g

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None) -> Tensor | None:
        return t


# ----------------------------------------------------------------------------
# Binary ops
# ----------------------------------------------------------------------------


class _Binary(Function):
    elementwise = True

    @staticmethod
    def _shapes(ctx: Context, a: Any, b: Any) -> None:
        ctx.sa = shape_of(a)
        ctx.sb = shape_of(b)


class Add(_Binary):
    ufunc = np.add

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        return np.asarray(np.add(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        return (
            unbroadcast(g, ctx.sa) if n[0] else None,
            unbroadcast(g, ctx.sb) if n[1] else None,
        )

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        r = add_opt(ta, tb)
        return None if r is None else expand_to(r, out.shape, out)


class Sub(_Binary):
    ufunc = np.subtract

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        return np.asarray(np.subtract(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        return (
            unbroadcast(g, ctx.sa) if n[0] else None,
            unbroadcast(-g, ctx.sb) if n[1] else None,
        )

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        r = add_opt(ta, None if tb is None else -tb)
        return None if r is None else expand_to(r, out.shape, out)


class Mul(_Binary):
    ufunc = np.multiply

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        if ctx.saving:
            n = ctx.needs_input_grad
            _save(ctx, *([0] if n[1] else []), *([1] if n[0] else []))
        return np.asarray(np.multiply(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * b, ctx.sa) if n[0] else None,
            unbroadcast(g * a, ctx.sb) if n[1] else None,
        )

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        r = add_opt(None if ta is None else ta * b, None if tb is None else a * tb)
        return None if r is None else expand_to(r, out.shape, out)


class Div(_Binary):
    ufunc = np.divide

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        if ctx.saving:
            _save(ctx, *([0] if ctx.needs_input_grad[1] else []), 1)
        res = np.divide(a, b)
        if res.dtype.kind != "f":
            res = res.astype(_dtype.get_default_dtype().np_dtype)
        return np.asarray(res)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        n = ctx.needs_input_grad
        ga = unbroadcast(g / b, ctx.sa) if n[0] else None
        gb = unbroadcast(-g * a / (b * b), ctx.sb) if n[1] else None
        return ga, gb

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        r = add_opt(None if ta is None else ta / b, None if tb is None else -tb * a / (b * b))
        return None if r is None else expand_to(r, out.shape, out)


class Pow(_Binary):
    ufunc = np.power

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        ctx.save_output()
        if isinstance(a, np.ndarray) and a.dtype.kind in "iu" and np.any(np.asarray(b) < 0):
            a = a.astype(_dtype.get_default_dtype().np_dtype)
        return np.asarray(np.power(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        n = ctx.needs_input_grad
        ga = gb = None
        if n[0]:
            if isinstance(b, int | float) and not isinstance(b, bool):
                ga = g * b * pow(a, b - 1) if b != 0 else g * 0.0
            else:
                ga = g * b * pow(a, b - 1)
            ga = unbroadcast(ga, ctx.sa)
        if n[1]:
            out = ctx.saved_output
            gb = unbroadcast(g * out * log(a), ctx.sb)
        return ga, gb

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        r = add_opt(
            None if ta is None else ta * b * pow(a, b - 1),
            None if tb is None else tb * out * log(a),
        )
        return None if r is None else expand_to(r, out.shape, out)


class Maximum(_Binary):
    ufunc = np.maximum

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        return np.asarray(np.maximum(a, b))

    @staticmethod
    def _weights(a: Any, b: Any) -> tuple[Tensor, Tensor]:
        ta = as_tensor(a)
        dt = ta.dtype if ta.dtype.is_floating else as_tensor(b).dtype
        gt = cast(ta > b, dt)
        eq = cast(ta == b, dt)
        wa = gt + 0.5 * eq
        return wa, 1.0 - wa

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        wa, wb = Maximum._weights(a, b)
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * wa, ctx.sa) if n[0] else None,
            unbroadcast(g * wb, ctx.sb) if n[1] else None,
        )

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        wa, wb = Maximum._weights(a, b)
        r = add_opt(None if ta is None else ta * wa, None if tb is None else tb * wb)
        return None if r is None else expand_to(r, out.shape, out)


class Minimum(_Binary):
    ufunc = np.minimum

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        return np.asarray(np.minimum(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        wa, wb = Maximum._weights(b, a)
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * wa, ctx.sa) if n[0] else None,
            unbroadcast(g * wb, ctx.sb) if n[1] else None,
        )

    @staticmethod
    def jvp(ctx: Context, out: Tensor, ta: Tensor | None, tb: Tensor | None) -> Tensor | None:
        a, b = ctx.inputs
        wa, wb = Maximum._weights(b, a)
        r = add_opt(None if ta is None else ta * wa, None if tb is None else tb * wb)
        return None if r is None else expand_to(r, out.shape, out)


class Atan2(_Binary):
    ufunc = np.arctan2

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        return np.asarray(np.arctan2(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        y, x = _two(ctx)
        den = x * x + y * y
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * x / den, ctx.sa) if n[0] else None,
            unbroadcast(-g * y / den, ctx.sb) if n[1] else None,
        )


class Remainder(_Binary):
    ufunc = np.remainder

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        return np.asarray(np.remainder(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        n = ctx.needs_input_grad
        return (
            unbroadcast(g, ctx.sa) if n[0] else None,
            unbroadcast(-g * floor(as_tensor(a) / b), ctx.sb) if n[1] else None,
        )


class Logaddexp(_Binary):
    ufunc = np.logaddexp

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        ctx.save_output()
        return np.asarray(np.logaddexp(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        out = ctx.saved_output
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * exp(as_tensor(a) - out), ctx.sa) if n[0] else None,
            unbroadcast(g * exp(as_tensor(b) - out), ctx.sb) if n[1] else None,
        )


class Hypot(_Binary):
    ufunc = np.hypot

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        _Binary._shapes(ctx, a, b)
        _save_tensor_args(ctx)
        ctx.save_output()
        return np.asarray(np.hypot(a, b))

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, b = _two(ctx)
        out = ctx.saved_output
        n = ctx.needs_input_grad
        return (
            unbroadcast(g * a / out, ctx.sa) if n[0] else None,
            unbroadcast(g * b / out, ctx.sb) if n[1] else None,
        )


class FloorDivide(_Binary):
    differentiable = False
    ufunc = np.floor_divide

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> Array:
        return np.asarray(np.floor_divide(a, b))


class Where(Function):
    """``where(cond, a, b)``: pick from ``a`` where ``cond`` is true, else ``b``."""

    elementwise = True

    @staticmethod
    def forward(ctx: Context, cond: Any, a: Any, b: Any) -> Array:
        ctx.sa = shape_of(a)
        ctx.sb = shape_of(b)
        ctx.cond = np.asarray(cond, dtype=bool)
        return np.where(cond, a, b)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[None, Tensor | None, Tensor | None]:
        n = ctx.needs_input_grad
        zero = 0.0
        c = ctx.inputs[0]
        ga = unbroadcast(where(c, g, zero), ctx.sa) if n[1] else None
        gb = unbroadcast(where(c, zero, g), ctx.sb) if n[2] else None
        return None, ga, gb

    @staticmethod
    def jvp(
        ctx: Context, out: Tensor, tc: Any, ta: Tensor | None, tb: Tensor | None
    ) -> Tensor | None:
        if ta is None and tb is None:
            return None
        za = ta if ta is not None else 0.0
        zb = tb if tb is not None else 0.0
        return expand_to(where(ctx.inputs[0], za, zb), out.shape, out)


class Clamp(Function):
    """Clamp to scalar bounds. The gradient is passed where the input is inside."""

    elementwise = True

    @staticmethod
    def forward(ctx: Context, x: Array, lo: Any = None, hi: Any = None) -> Array:
        ctx.save_inputs(0)
        ctx.lo, ctx.hi = lo, hi
        return np.clip(x, lo, hi).astype(x.dtype, copy=False)

    @staticmethod
    def _mask(x: Tensor, lo: Any, hi: Any) -> Tensor:
        m = Tensor._wrap(np.ones(x.shape, dtype=bool))
        if lo is not None:
            m = m & (x >= lo)
        if hi is not None:
            m = m & (x <= hi)
        return cast(m, x.dtype)

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> Tensor:
        (x,) = ctx.saved_inputs
        return g * Clamp._mask(x, ctx.lo, ctx.hi)

    @staticmethod
    def jvp(ctx: Context, out: Tensor, t: Tensor | None, *rest: Any) -> Tensor | None:
        return None if t is None else t * Clamp._mask(ctx.inputs[0], ctx.lo, ctx.hi)


class Compare(Function):
    """Comparisons and logical ops. Their outputs are bool and carry no gradient."""

    differentiable = False
    elementwise = True
    _OPS: ClassVar[dict[str, Any]] = {
        "eq": np.equal,
        "ne": np.not_equal,
        "lt": np.less,
        "le": np.less_equal,
        "gt": np.greater,
        "ge": np.greater_equal,
        "and": np.logical_and,
        "or": np.logical_or,
        "xor": np.logical_xor,
        "not": np.logical_not,
        "isnan": np.isnan,
        "isinf": np.isinf,
        "isfinite": np.isfinite,
    }

    @staticmethod
    def forward(ctx: Context, *args: Any, op: str = "eq") -> Array:
        return np.asarray(Compare._OPS[op](*args))


def _save(ctx: Context, *idx: int) -> None:
    """Save the tensor inputs among ``idx`` for backward."""
    if not ctx.saving:
        return
    keep = [i for i in idx if isinstance(ctx.inputs[i], Tensor)]
    ctx.saved_idx = keep
    ctx.save_inputs(*keep)


def _save_tensor_args(ctx: Context) -> None:
    if ctx.saving:
        _save(ctx, *range(len(ctx.inputs)))


def _two(ctx: Context) -> tuple[Any, Any]:
    """Return the two operands, using saved (version checked) tensors.

    Tensor operands that were not saved come back as None.
    """
    vals = [None if isinstance(a, Tensor) else a for a in ctx.inputs]
    for i, t in zip(ctx.saved_idx, ctx.saved_inputs):
        vals[i] = t
    return vals[0], vals[1]


# ----------------------------------------------------------------------------
# Functional API
# ----------------------------------------------------------------------------


def _bin(cls: type[Function], a: Any, b: Any) -> Tensor:
    if not isinstance(a, Tensor):
        a = _lift(a, b)
    if not isinstance(b, Tensor):
        b = _lift(b, a)
    return cls.apply(a, b)


def _lift(x: Any, other: Any) -> Any:
    """Keep Python scalars as weak scalars; turn arrays and lists into tensors."""
    if isinstance(x, bool | int | float):
        if not isinstance(other, Tensor):
            return Tensor(x)
        return x
    if isinstance(x, np.generic):
        return x.item()
    return Tensor(x)


def add(a: Any, b: Any) -> Tensor:
    return _bin(Add, a, b)


def sub(a: Any, b: Any) -> Tensor:
    return _bin(Sub, a, b)


def mul(a: Any, b: Any) -> Tensor:
    return _bin(Mul, a, b)


def div(a: Any, b: Any) -> Tensor:
    return _bin(Div, a, b)


def pow(a: Any, b: Any) -> Tensor:
    return _bin(Pow, a, b)


def maximum(a: Any, b: Any) -> Tensor:
    return _bin(Maximum, a, b)


def minimum(a: Any, b: Any) -> Tensor:
    return _bin(Minimum, a, b)


def atan2(a: Any, b: Any) -> Tensor:
    return _bin(Atan2, a, b)


def remainder(a: Any, b: Any) -> Tensor:
    return _bin(Remainder, a, b)


def logaddexp(a: Any, b: Any) -> Tensor:
    return _bin(Logaddexp, a, b)


def hypot(a: Any, b: Any) -> Tensor:
    return _bin(Hypot, a, b)


def floor_divide(a: Any, b: Any) -> Tensor:
    return _bin(FloorDivide, a, b)


def where(cond: Any, a: Any, b: Any) -> Tensor:
    """Elementwise select. ``cond`` is not differentiated."""
    c = cond if isinstance(cond, Tensor) else Tensor._wrap(np.asarray(cond, dtype=bool))
    if not isinstance(a, Tensor):
        a = _lift(a, b)
    if not isinstance(b, Tensor):
        b = _lift(b, a)
    if not isinstance(a, Tensor) and not isinstance(b, Tensor):
        a = Tensor(a)
    return Where.apply(c, a, b)


def clamp(x: Tensor, min: Any = None, max: Any = None) -> Tensor:
    """Clamp ``x`` to ``[min, max]``. Tensor bounds use maximum/minimum."""
    if isinstance(min, Tensor) or isinstance(max, Tensor):
        out = x
        if min is not None:
            out = maximum(out, min)
        if max is not None:
            out = minimum(out, max)
        return out
    return Clamp.apply(x, min, max)


def neg(x: Tensor) -> Tensor:
    return Neg.apply(as_tensor(x))


def abs(x: Tensor) -> Tensor:
    return Abs.apply(as_tensor(x))


def exp(x: Tensor) -> Tensor:
    return Exp.apply(as_tensor(x))


def exp2(x: Tensor) -> Tensor:
    return Exp2.apply(as_tensor(x))


def expm1(x: Tensor) -> Tensor:
    return Expm1.apply(as_tensor(x))


def log(x: Tensor) -> Tensor:
    return Log.apply(as_tensor(x))


def log2(x: Tensor) -> Tensor:
    return Log2.apply(as_tensor(x))


def log10(x: Tensor) -> Tensor:
    return Log10.apply(as_tensor(x))


def log1p(x: Tensor) -> Tensor:
    return Log1p.apply(as_tensor(x))


def sqrt(x: Tensor) -> Tensor:
    return Sqrt.apply(as_tensor(x))


def rsqrt(x: Tensor) -> Tensor:
    return Rsqrt.apply(as_tensor(x))


def square(x: Tensor) -> Tensor:
    return Square.apply(as_tensor(x))


def reciprocal(x: Tensor) -> Tensor:
    return Reciprocal.apply(as_tensor(x))


def sin(x: Tensor) -> Tensor:
    return Sin.apply(as_tensor(x))


def cos(x: Tensor) -> Tensor:
    return Cos.apply(as_tensor(x))


def tan(x: Tensor) -> Tensor:
    return Tan.apply(as_tensor(x))


def asin(x: Tensor) -> Tensor:
    return Asin.apply(as_tensor(x))


def acos(x: Tensor) -> Tensor:
    return Acos.apply(as_tensor(x))


def atan(x: Tensor) -> Tensor:
    return Atan.apply(as_tensor(x))


def sinh(x: Tensor) -> Tensor:
    return Sinh.apply(as_tensor(x))


def cosh(x: Tensor) -> Tensor:
    return Cosh.apply(as_tensor(x))


def tanh(x: Tensor) -> Tensor:
    return Tanh.apply(as_tensor(x))


def asinh(x: Tensor) -> Tensor:
    return Asinh.apply(as_tensor(x))


def acosh(x: Tensor) -> Tensor:
    return Acosh.apply(as_tensor(x))


def atanh(x: Tensor) -> Tensor:
    return Atanh.apply(as_tensor(x))


def sigmoid(x: Tensor) -> Tensor:
    return Sigmoid.apply(as_tensor(x))


def logsigmoid(x: Tensor) -> Tensor:
    return LogSigmoid.apply(as_tensor(x))


def softplus(x: Tensor, beta: float = 1.0) -> Tensor:
    return Softplus.apply(as_tensor(x), beta=beta)


def relu(x: Tensor) -> Tensor:
    return Relu.apply(as_tensor(x))


def relu6(x: Tensor) -> Tensor:
    return Hardtanh.apply(as_tensor(x), min_val=0.0, max_val=6.0)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    return LeakyRelu.apply(as_tensor(x), negative_slope=negative_slope)


def elu(x: Tensor, alpha: float = 1.0) -> Tensor:
    return Elu.apply(as_tensor(x), alpha=alpha)


def selu(x: Tensor) -> Tensor:
    return Selu.apply(as_tensor(x))


def gelu(x: Tensor, approximate: str = "none") -> Tensor:
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")
    return Gelu.apply(as_tensor(x), approximate=approximate)


def silu(x: Tensor) -> Tensor:
    return Silu.apply(as_tensor(x))


def mish(x: Tensor) -> Tensor:
    return Mish.apply(as_tensor(x))


def hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor:
    return Hardtanh.apply(as_tensor(x), min_val=min_val, max_val=max_val)


def hardsigmoid(x: Tensor) -> Tensor:
    return Hardsigmoid.apply(as_tensor(x))


def hardswish(x: Tensor) -> Tensor:
    return Hardswish.apply(as_tensor(x))


def softsign(x: Tensor) -> Tensor:
    return Softsign.apply(as_tensor(x))


def erf(x: Tensor) -> Tensor:
    return Erf.apply(as_tensor(x))


def erfc(x: Tensor) -> Tensor:
    return Erfc.apply(as_tensor(x))


def sign(x: Tensor) -> Tensor:
    return Sign.apply(as_tensor(x))


def floor(x: Tensor) -> Tensor:
    return Floor.apply(as_tensor(x))


def ceil(x: Tensor) -> Tensor:
    return Ceil.apply(as_tensor(x))


def round(x: Tensor) -> Tensor:
    return Round.apply(as_tensor(x))


def trunc(x: Tensor) -> Tensor:
    return Trunc.apply(as_tensor(x))


def cast(x: Any, dtype: Any) -> Tensor:
    """Cast to ``dtype`` (a spindle dtype, numpy dtype or name)."""
    d = _dtype.resolve(dtype)
    assert d is not None
    t = as_tensor(x)
    if t._data.dtype == d.np_dtype:
        return t
    return Cast.apply(t, dtype=d.np_dtype)


def clone(x: Tensor) -> Tensor:
    return Clone.apply(x)


def alias(x: Tensor) -> Tensor:
    return Alias.apply(x)


def _cmp(op: str, *args: Any) -> Tensor:
    return Compare.apply(*[a if isinstance(a, Tensor) else _lift_cmp(a) for a in args], op=op)


def _lift_cmp(x: Any) -> Any:
    if isinstance(x, bool | int | float):
        return x
    return Tensor(x)


def eq(a: Any, b: Any) -> Tensor:
    return _cmp("eq", a, b)


def ne(a: Any, b: Any) -> Tensor:
    return _cmp("ne", a, b)


def lt(a: Any, b: Any) -> Tensor:
    return _cmp("lt", a, b)


def le(a: Any, b: Any) -> Tensor:
    return _cmp("le", a, b)


def gt(a: Any, b: Any) -> Tensor:
    return _cmp("gt", a, b)


def ge(a: Any, b: Any) -> Tensor:
    return _cmp("ge", a, b)


def logical_and(a: Any, b: Any) -> Tensor:
    return _cmp("and", a, b)


def logical_or(a: Any, b: Any) -> Tensor:
    return _cmp("or", a, b)


def logical_xor(a: Any, b: Any) -> Tensor:
    return _cmp("xor", a, b)


def logical_not(a: Any) -> Tensor:
    return _cmp("not", a)


def isnan(a: Any) -> Tensor:
    return _cmp("isnan", a)


def isinf(a: Any) -> Tensor:
    return _cmp("isinf", a)


def isfinite(a: Any) -> Tensor:
    return _cmp("isfinite", a)
