"""Sample inputs for every differentiable op.

Each entry gives a function of tensors and a generator of sample arguments.
Float numpy arrays in a sample become float64 tensors that require grad;
``Const`` wraps arrays that should stay constant. The gradient tests and the
coverage test are generated from this list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import spindle as sp
import spindle.nn.functional as F
from spindle.utils import checkpoint

Sample = tuple[tuple[Any, ...], dict[str, Any]]


@dataclass
class Const:
    value: Any


@dataclass
class OpInfo:
    name: str
    fn: Callable[..., Any]
    samples: Callable[[np.random.Generator], list[Sample]]
    second_order: bool = True
    jvp: bool = True
    eps: float = 1e-6
    atol: float = 1e-5
    rtol: float = 1e-3
    tags: list[str] = field(default_factory=list)


def to_inputs(args: tuple[Any, ...]) -> list[Any]:
    out: list[Any] = []
    for a in args:
        if isinstance(a, Const):
            v = a.value
            out.append(sp.tensor(v) if isinstance(v, np.ndarray) else v)
        elif isinstance(a, np.ndarray) and a.dtype.kind == "f":
            out.append(sp.tensor(a.astype(np.float64), requires_grad=True))
        elif isinstance(a, np.ndarray):
            out.append(sp.tensor(a))
        else:
            out.append(a)
    return out


# -- value generators --------------------------------------------------------


def normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape)


def positive(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.uniform(0.5, 2.0, shape)


def unit(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.uniform(-0.85, 0.85, shape)


def above_one(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.uniform(1.2, 3.0, shape)


def nonzero(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.uniform(0.2, 2.0, shape) * rng.choice([-1.0, 1.0], shape)


def off_grid(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Values away from integers and half integers (for floor/round)."""
    return np.floor(rng.uniform(-3, 3, shape)) + rng.uniform(0.1, 0.4, shape)


UNARY_SHAPES = [(), (4,), (2, 3), (2, 1, 3)]
BINARY_SHAPES = [
    ((2, 3), (2, 3)),
    ((2, 3), (3,)),
    ((3, 1), (1, 4)),
    ((), (2, 2)),
    ((2, 1, 3), (4, 1)),
]


def unary(
    gen: Callable[..., np.ndarray], **kw: Any
) -> Callable[[np.random.Generator], list[Sample]]:
    def make(rng: np.random.Generator) -> list[Sample]:
        return [((gen(rng, s),), dict(kw)) for s in UNARY_SHAPES]

    return make


def binary(
    ga: Callable[..., np.ndarray], gb: Callable[..., np.ndarray]
) -> Callable[[np.random.Generator], list[Sample]]:
    def make(rng: np.random.Generator) -> list[Sample]:
        out: list[Sample] = [((ga(rng, a), gb(rng, b)), {}) for a, b in BINARY_SHAPES]
        out.append(((ga(rng, (2, 3)), float(gb(rng, ()))), {}))
        out.append(((float(ga(rng, ())), gb(rng, (3,))), {}))
        return out

    return make


def fixed(
    *samples: Callable[[np.random.Generator], Sample],
) -> Callable[[np.random.Generator], list[Sample]]:
    def make(rng: np.random.Generator) -> list[Sample]:
        return [s(rng) for s in samples]

    return make


def args(*a: Any, **kw: Any) -> Callable[[np.random.Generator], Sample]:
    """Sample builder: callables in ``a`` are called with ``rng``."""

    def make(rng: np.random.Generator) -> Sample:
        vals = tuple(x(rng) if callable(x) and not isinstance(x, type) else x for x in a)
        return vals, dict(kw)

    return make


def N(*shape: int) -> Callable[[np.random.Generator], np.ndarray]:
    return lambda rng: rng.standard_normal(shape)


def P(*shape: int) -> Callable[[np.random.Generator], np.ndarray]:
    return lambda rng: rng.uniform(0.5, 2.0, shape)


def NZ(*shape: int) -> Callable[[np.random.Generator], np.ndarray]:
    return lambda rng: nonzero(rng, shape)


def C(value: Any) -> Callable[[np.random.Generator], Const]:
    return lambda rng: Const(value)


def spd_input(rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((3, 3))


def _sym_pd(x: sp.Tensor) -> sp.Tensor:
    return (x + x.mT) * 0.5 + 3.0 * sp.eye(x.shape[-1], dtype=sp.float64)


def _inplace_view(x: sp.Tensor, v: sp.Tensor) -> sp.Tensor:
    y = x * 1.0
    row = y[1]
    row.mul_(v)
    return y * 2.0


def _inplace_setitem(x: sp.Tensor, v: sp.Tensor) -> sp.Tensor:
    y = x * 1.0
    y[0, 1:] = v
    return y.exp()


def _inplace_chain(x: sp.Tensor) -> sp.Tensor:
    y = x * 2.0
    y.add_(x.exp()).mul_(2.0).sub_(1.0).div_(3.0).pow_(2.0)
    return y


def _well_conditioned(rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((3, 3)) + 3.0 * np.eye(3)


def _batched_wc(rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((2, 3, 3)) + 3.0 * np.eye(3)


OPS: list[OpInfo] = [
    # unary elementwise
    OpInfo("neg", sp.neg, unary(normal)),
    OpInfo("abs", sp.abs, unary(nonzero)),
    OpInfo("exp", sp.exp, unary(normal)),
    OpInfo("exp2", sp.exp2, unary(normal)),
    OpInfo("expm1", sp.expm1, unary(normal)),
    OpInfo("log", sp.log, unary(positive)),
    OpInfo("log2", sp.log2, unary(positive)),
    OpInfo("log10", sp.log10, unary(positive)),
    OpInfo("log1p", sp.log1p, unary(positive)),
    OpInfo("sqrt", sp.sqrt, unary(positive)),
    OpInfo("rsqrt", sp.rsqrt, unary(positive)),
    OpInfo("square", sp.square, unary(normal)),
    OpInfo("reciprocal", sp.reciprocal, unary(nonzero)),
    OpInfo("sin", sp.sin, unary(normal)),
    OpInfo("cos", sp.cos, unary(normal)),
    OpInfo("tan", sp.tan, unary(unit)),
    OpInfo("asin", sp.asin, unary(unit)),
    OpInfo("acos", sp.acos, unary(unit)),
    OpInfo("atan", sp.atan, unary(normal)),
    OpInfo("sinh", sp.sinh, unary(normal)),
    OpInfo("cosh", sp.cosh, unary(normal)),
    OpInfo("tanh", sp.tanh, unary(normal)),
    OpInfo("asinh", sp.asinh, unary(normal)),
    OpInfo("acosh", sp.acosh, unary(above_one)),
    OpInfo("atanh", sp.atanh, unary(unit)),
    OpInfo("sigmoid", sp.sigmoid, unary(normal)),
    OpInfo("logsigmoid", sp.logsigmoid, unary(normal)),
    OpInfo("softplus", sp.softplus, unary(normal)),
    OpInfo("softplus_beta", sp.softplus, unary(normal, beta=2.0)),
    OpInfo("relu", sp.relu, unary(nonzero)),
    OpInfo("relu6", sp.relu6, unary(nonzero)),
    OpInfo("leaky_relu", sp.leaky_relu, unary(nonzero, negative_slope=0.2)),
    OpInfo("elu", sp.elu, unary(nonzero, alpha=0.7)),
    OpInfo("selu", sp.selu, unary(nonzero)),
    OpInfo("gelu", sp.gelu, unary(normal)),
    OpInfo("gelu_tanh", sp.gelu, unary(normal, approximate="tanh")),
    OpInfo("silu", sp.silu, unary(normal)),
    OpInfo("mish", sp.mish, unary(normal)),
    OpInfo("hardtanh", sp.hardtanh, unary(lambda r, s: nonzero(r, s) * 0.8)),
    OpInfo("hardsigmoid", sp.hardsigmoid, unary(lambda r, s: nonzero(r, s) * 2.5)),
    OpInfo("hardswish", sp.hardswish, unary(lambda r, s: nonzero(r, s) * 2.5)),
    OpInfo("softsign", sp.softsign, unary(nonzero)),
    OpInfo("erf", sp.erf, unary(normal)),
    OpInfo("erfc", sp.erfc, unary(normal)),
    OpInfo("sign", sp.sign, unary(nonzero)),
    OpInfo("floor", sp.floor, unary(off_grid)),
    OpInfo("ceil", sp.ceil, unary(off_grid)),
    OpInfo("round", sp.round, unary(off_grid)),
    OpInfo("trunc", sp.trunc, unary(off_grid)),
    OpInfo("clone", sp.clone, unary(normal)),
    OpInfo("alias", lambda x: x.view_as_self() * 1.0, unary(normal)),
    OpInfo(
        "cast",
        lambda x: x.astype(sp.float32).astype(sp.float64),
        unary(normal),
        eps=1e-2,
        atol=1e-3,
    ),
    # binary elementwise
    OpInfo("add", sp.add, binary(normal, normal)),
    OpInfo("sub", sp.sub, binary(normal, normal)),
    OpInfo("mul", sp.mul, binary(normal, normal)),
    OpInfo("div", sp.div, binary(normal, nonzero)),
    OpInfo("pow", sp.pow, binary(positive, normal)),
    OpInfo(
        "pow_scalar",
        sp.pow,
        fixed(args(N(2, 3), 3), args(P(2, 3), 2.5), args(P(2, 3), -1.5), args(N(3), 0)),
    ),
    OpInfo("rpow_scalar", lambda b, x: b**x, fixed(args(2.0, N(2, 3)), args(0.5, N(4)))),
    OpInfo("maximum", sp.maximum, binary(normal, normal)),
    OpInfo("minimum", sp.minimum, binary(normal, normal)),
    OpInfo("atan2", sp.atan2, binary(nonzero, nonzero)),
    OpInfo("remainder", sp.remainder, binary(off_grid, lambda r, s: positive(r, s) + 1.3)),
    OpInfo("logaddexp", sp.logaddexp, binary(normal, normal)),
    OpInfo("hypot", sp.hypot, binary(nonzero, nonzero)),
    OpInfo(
        "where",
        sp.where,
        fixed(
            args(lambda r: Const(r.random((2, 3)) > 0.5), N(2, 3), N(2, 3)),
            args(lambda r: Const(r.random((2, 1)) > 0.5), N(3), N(2, 3)),
            args(lambda r: Const(r.random((4,)) > 0.5), N(4), 0.0),
        ),
    ),
    OpInfo(
        "clamp",
        sp.clamp,
        fixed(
            args(N(3, 4), -0.5, 0.5),
            args(N(5), None, 0.2),
            args(N(5), -0.3, None),
        ),
    ),
    OpInfo(
        "clamp_tensor", sp.clamp, fixed(args(N(3, 4), N(4), lambda r: r.standard_normal(4) + 2))
    ),
    # reductions
    OpInfo(
        "sum",
        sp.sum,
        fixed(
            args(N(2, 3, 4)),
            args(N(2, 3, 4), 1),
            args(N(2, 3, 4), (0, 2), keepdim=True),
            args(N(3), -1),
            args(N()),
        ),
    ),
    OpInfo(
        "mean",
        sp.mean,
        fixed(args(N(2, 3, 4)), args(N(2, 3, 4), (1, 2)), args(N(2, 3), 0, keepdim=True)),
    ),
    OpInfo("prod", sp.prod, fixed(args(NZ(2, 3)), args(NZ(2, 3, 2), 1), args(NZ(4), 0, True))),
    OpInfo("amax", sp.amax, fixed(args(N(3, 4)), args(N(3, 4), 1), args(N(2, 3, 2), (0, 2), True))),
    OpInfo("amin", sp.amin, fixed(args(N(3, 4)), args(N(3, 4), 0, True))),
    OpInfo(
        "amax_ties",
        lambda x: sp.amax(x * 0.0 + sp.tensor([[1.0, 1.0, 0.5]], dtype=sp.float64) + x * 1e-9, 1),
        fixed(args(N(2, 3))),
        jvp=True,
        atol=1e-4,
    ),
    OpInfo("max_dim", lambda x, d: sp.max(x, d)[0], fixed(args(N(3, 4), 1), args(N(3, 4), 0))),
    OpInfo("min_dim", lambda x, d: sp.min(x, d, keepdim=True)[0], fixed(args(N(3, 4), 1))),
    OpInfo(
        "var",
        sp.var,
        fixed(args(N(3, 4)), args(N(3, 4), 1), args(N(3, 4), 0, True, 0)),
    ),
    OpInfo("std", sp.std, fixed(args(N(3, 4)), args(N(3, 4), 1, False, 0))),
    OpInfo(
        "logsumexp",
        sp.logsumexp,
        fixed(args(N(3, 4)), args(N(3, 4), 1), args(N(2, 3, 2), (0, 2), True)),
    ),
    OpInfo(
        "norm",
        sp.norm,
        fixed(
            args(N(3, 4)),
            args(NZ(3, 4), 1),
            args(N(3, 4), float("inf"), 1),
            args(NZ(3, 4), 3, 0),
            args(N(3, 4), 2, 1, True),
        ),
    ),
    OpInfo("cumsum", sp.cumsum, fixed(args(N(3, 4), 1), args(N(3, 4), 0), args(N(5), -1))),
    OpInfo("cumprod", sp.cumprod, fixed(args(NZ(3, 4), 1), args(NZ(5), 0))),
    OpInfo("softmax", sp.softmax, fixed(args(N(3, 4), -1), args(N(2, 3, 2), 1))),
    OpInfo("log_softmax", sp.log_softmax, fixed(args(N(3, 4), -1), args(N(2, 3, 2), 0))),
    # shape
    OpInfo("reshape", sp.reshape, fixed(args(N(2, 6), (3, 4)), args(N(2, 3), (-1,)))),
    OpInfo("view", lambda x: x.view(3, 2) * 2.0, fixed(args(N(2, 3)))),
    OpInfo("flatten", sp.flatten, fixed(args(N(2, 3, 2)), args(N(2, 3, 2), 1))),
    OpInfo("unflatten", sp.unflatten, fixed(args(N(2, 6), 1, (2, 3)))),
    OpInfo("permute", sp.permute, fixed(args(N(2, 3, 4), (2, 0, 1)))),
    OpInfo("transpose", sp.transpose, fixed(args(N(2, 3, 4), 0, 2))),
    OpInfo("T", lambda x: x.T, fixed(args(N(2, 3)))),
    OpInfo("mT", lambda x: x.mT, fixed(args(N(2, 3, 4)))),
    OpInfo("movedim", sp.movedim, fixed(args(N(2, 3, 4), 0, -1), args(N(2, 3, 4), (0, 1), (2, 0)))),
    OpInfo("expand", sp.expand, fixed(args(N(3, 1), (2, 3, 4)), args(N(1), (5,)))),
    OpInfo("squeeze", sp.squeeze, fixed(args(N(2, 1, 3, 1)), args(N(2, 1, 3), 1))),
    OpInfo("unsqueeze", sp.unsqueeze, fixed(args(N(2, 3), 1), args(N(2, 3), -1))),
    OpInfo(
        "cat",
        lambda *xs, dim=0: sp.cat(list(xs), dim),
        fixed(args(N(2, 3), N(1, 3)), args(N(2, 3), N(2, 2), N(2, 1), dim=1)),
    ),
    OpInfo(
        "stack",
        lambda *xs, dim=0: sp.stack(list(xs), dim),
        fixed(args(N(2, 3), N(2, 3)), args(N(3), N(3), N(3), dim=1)),
    ),
    OpInfo(
        "split",
        lambda x, s, d: sp.split(x, s, d),
        fixed(args(N(5, 2), 2, 0), args(N(2, 5), [1, 4], 1)),
    ),
    OpInfo("chunk", lambda x: sp.chunk(x, 3, 1), fixed(args(N(2, 7)))),
    OpInfo("unbind", lambda x: sp.unbind(x, 1), fixed(args(N(2, 3)))),
    OpInfo("narrow", sp.narrow, fixed(args(N(4, 5), 1, 1, 3))),
    OpInfo("flip", sp.flip, fixed(args(N(2, 3, 4), (0, 2)), args(N(4), 0))),
    OpInfo(
        "roll",
        sp.roll,
        fixed(args(N(3, 4), 1, 1), args(N(3, 4), (1, -2), (0, 1)), args(N(3, 4), 5)),
    ),
    OpInfo("pad", sp.pad, fixed(args(N(2, 3), (1, 2)), args(N(1, 2, 3), (1, 0, 2, 1), 0.5))),
    OpInfo("repeat", sp.repeat, fixed(args(N(2, 3), (2, 1)), args(N(3), (2, 2)))),
    OpInfo("repeat_interleave", sp.repeat_interleave, fixed(args(N(2, 3), 2, 1))),
    OpInfo("tril", sp.tril, fixed(args(N(3, 4)), args(N(2, 3, 3), -1))),
    OpInfo("triu", sp.triu, fixed(args(N(3, 4), 1))),
    OpInfo("diagonal", sp.diagonal, fixed(args(N(3, 4)), args(N(2, 3, 3), 1, 1, 2))),
    OpInfo("diag_embed", sp.diag_embed, fixed(args(N(3)), args(N(2, 3)))),
    OpInfo(
        "broadcast_tensors",
        lambda a, b: sp.broadcast_tensors(a, b),
        fixed(args(N(3, 1), N(4))),
    ),
    # indexing
    OpInfo(
        "getitem_basic",
        lambda x, k: x[k],
        fixed(
            args(N(4, 5), (1, slice(1, 4))),
            args(N(4, 5), (slice(None, None, -2), None, Ellipsis)),
            args(N(3, 4, 2), (Ellipsis, 1)),
            args(N(5), -1),
        ),
    ),
    OpInfo(
        "getitem_advanced",
        lambda x, k: x[k],
        fixed(
            args(N(5, 3), (np.array([0, 2, 2, 4]),)),
            args(N(4, 3), (np.array([0, 1, 1]), np.array([2, 0, 0]))),
            args(N(4, 3), (slice(None), np.array([[0, 2], [1, 1]]))),
            args(
                N(3, 3),
                (np.array([[True, False, True], [False, False, True], [True, True, False]]),),
            ),
        ),
    ),
    OpInfo(
        "index_set",
        sp.index_set,
        fixed(args(N(4, 3), (1,), N(3)), args(N(4, 3), (slice(0, 2), 1), N(2))),
    ),
    OpInfo(
        "index_add",
        sp.index_add,
        fixed(args(N(4, 3), (np.array([0, 2, 0]),), N(3, 3)), args(N(5), (slice(1, 3),), N(2))),
    ),
    OpInfo(
        "gather",
        sp.gather,
        fixed(
            args(N(3, 4), 1, np.array([[0, 0, 3], [1, 2, 1], [3, 3, 3]])),
            args(N(3, 4), 0, np.array([[0, 2, 1, 1]])),
        ),
    ),
    OpInfo(
        "scatter",
        sp.scatter,
        fixed(args(N(3, 4), 1, np.array([[0, 2], [1, 3], [3, 0]]), N(3, 2))),
    ),
    OpInfo(
        "scatter_add",
        sp.scatter_add,
        fixed(args(N(3, 4), 1, np.array([[0, 0], [1, 3], [3, 3]]), N(3, 2))),
    ),
    OpInfo("index_select", sp.index_select, fixed(args(N(4, 3), 0, np.array([3, 0, 0])))),
    OpInfo(
        "masked_fill",
        sp.masked_fill,
        fixed(args(N(3, 4), lambda r: Const(r.random((3, 4)) > 0.5), -1.5)),
    ),
    OpInfo(
        "sort",
        lambda x, d: sp.sort(x, d, descending=True)[0],
        fixed(args(N(3, 4), 1), args(N(5), 0)),
    ),
    OpInfo("topk", lambda x: sp.topk(x, 2, 1)[0], fixed(args(N(3, 5)))),
    OpInfo("inplace_view", _inplace_view, fixed(args(N(3, 4), N(4)))),
    OpInfo("inplace_setitem", _inplace_setitem, fixed(args(N(3, 4), N(3)))),
    OpInfo("inplace_chain", _inplace_chain, fixed(args(N(3, 4)))),
    # linear algebra
    OpInfo(
        "matmul",
        sp.matmul,
        fixed(
            args(N(2, 3), N(3, 4)),
            args(N(3), N(3, 2)),
            args(N(2, 3), N(3)),
            args(N(3), N(3)),
            args(N(2, 1, 2, 3), N(3, 3, 2)),
        ),
    ),
    OpInfo(
        "einsum",
        lambda eq, *ops: sp.einsum(eq, *ops),
        fixed(
            args("ij,jk->ik", N(2, 3), N(3, 4)),
            args("bij,bjk->bik", N(2, 2, 3), N(2, 3, 2)),
            args("i,i->", N(4), N(4)),
            args("ij->j", N(3, 4)),
            args("...ij,jk->...ik", N(2, 2, 3), N(3, 2)),
            args("ij,kl->ijkl", N(2, 2), N(2, 1)),
            args("ijk,jk->i", N(2, 3, 2), N(3, 2)),
        ),
    ),
    OpInfo("outer", sp.outer, fixed(args(N(3), N(4)))),
    OpInfo("dot", sp.dot, fixed(args(N(4), N(4)))),
    OpInfo(
        "tensordot", sp.tensordot, fixed(args(N(2, 3, 4), N(3, 4, 2)), args(N(2, 3), N(3, 2), 1))
    ),
    OpInfo("trace", sp.trace, fixed(args(N(3, 3)), args(N(2, 3, 3)))),
    OpInfo("inv", sp.inv, fixed(args(_well_conditioned), args(_batched_wc))),
    OpInfo("det", sp.det, fixed(args(_well_conditioned), args(_batched_wc))),
    OpInfo(
        "solve", sp.solve, fixed(args(_well_conditioned, N(3, 2)), args(_well_conditioned, N(3)))
    ),
    OpInfo("cholesky", lambda x: sp.cholesky(_sym_pd(x)), fixed(args(spd_input))),
    # neural network ops
    OpInfo(
        "conv1d",
        F.conv1d,
        fixed(
            args(N(2, 2, 7), N(3, 2, 3)),
            args(N(1, 2, 8), N(4, 1, 2), N(4), stride=2, padding=1, groups=2),
            args(N(1, 1, 9), N(2, 1, 3), dilation=2, padding="same"),
        ),
    ),
    OpInfo(
        "conv2d",
        F.conv2d,
        fixed(
            args(N(1, 2, 5, 5), N(3, 2, 3, 3), N(3)),
            args(N(2, 2, 6, 5), N(2, 2, 2, 3), stride=(2, 1), padding=(1, 0)),
            args(N(1, 4, 5, 5), N(4, 2, 3, 3), groups=2, dilation=(1, 2), padding=2),
        ),
    ),
    OpInfo("unfold", F.unfold, fixed(args(N(1, 2, 4, 5), (2, 3), (2, 1), 1))),
    OpInfo(
        "max_pool2d",
        F.max_pool2d,
        fixed(args(N(1, 2, 4, 4), 2), args(N(2, 1, 5, 5), 3, 2, 1)),
    ),
    OpInfo("max_pool1d", F.max_pool1d, fixed(args(N(2, 2, 6), 2))),
    OpInfo(
        "avg_pool2d",
        F.avg_pool2d,
        fixed(args(N(1, 2, 4, 4), 2), args(N(1, 1, 5, 5), 3, 2, 1)),
    ),
    OpInfo("avg_pool1d", F.avg_pool1d, fixed(args(N(2, 2, 6), 3, 1))),
    OpInfo(
        "adaptive_avg_pool2d",
        F.adaptive_avg_pool2d,
        fixed(args(N(1, 2, 4, 4), 2), args(N(1, 1, 5, 3), (2, 2))),
    ),
    OpInfo(
        "layer_norm",
        F.layer_norm,
        fixed(args(N(2, 3, 4), (4,), N(4), N(4)), args(N(2, 3, 4), (3, 4))),
    ),
    OpInfo(
        "batch_norm",
        lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
        fixed(args(N(4, 3), N(3), N(3)), args(N(2, 3, 2, 2), N(3), N(3))),
    ),
    OpInfo("group_norm", F.group_norm, fixed(args(N(2, 4, 3), 2, N(4), N(4)))),
    # composite layers and losses
    OpInfo("linear", F.linear, fixed(args(N(3, 4), N(2, 4), N(2)), args(N(2, 3, 4), N(5, 4)))),
    OpInfo(
        "dropout",
        lambda x: F.dropout(x, 0.4, True, generator=sp.Generator(3)),
        fixed(args(N(3, 4))),
    ),
    OpInfo("embedding", F.embedding, fixed(args(np.array([[0, 2], [2, 1]]), N(3, 4)))),
    OpInfo(
        "scaled_dot_product_attention",
        F.scaled_dot_product_attention,
        fixed(
            args(N(2, 3, 4), N(2, 5, 4), N(2, 5, 3)),
            args(N(1, 4, 2), N(1, 4, 2), N(1, 4, 2), is_causal=True),
            args(N(1, 2, 2), N(1, 3, 2), N(1, 3, 2), C(np.array([[True, False, True]] * 2))),
        ),
    ),
    OpInfo("normalize", F.normalize, fixed(args(N(3, 4)), args(N(3, 4), 1.0, 0))),
    OpInfo("cosine_similarity", F.cosine_similarity, fixed(args(N(3, 4), N(3, 4)))),
    OpInfo("mse_loss", F.mse_loss, fixed(args(N(3, 4), N(3, 4)), args(N(5), N(5), "sum"))),
    OpInfo("l1_loss", F.l1_loss, fixed(args(N(3, 4), C(np.zeros((3, 4)))))),
    OpInfo(
        "huber_loss",
        F.huber_loss,
        fixed(
            args(
                lambda r: r.choice([-1, 1], (3, 4)) * r.uniform(0.1, 0.8, (3, 4)) * 2,
                C(np.zeros((3, 4))),
                0.7,
            )
        ),
    ),
    OpInfo("smooth_l1_loss", F.smooth_l1_loss, fixed(args(N(3, 4), C(np.full((3, 4), 0.05)), 0.5))),
    OpInfo(
        "binary_cross_entropy",
        F.binary_cross_entropy,
        fixed(
            args(lambda r: r.uniform(0.1, 0.9, (3, 4)), C(np.random.default_rng(0).random((3, 4))))
        ),
    ),
    OpInfo(
        "bce_with_logits",
        F.binary_cross_entropy_with_logits,
        fixed(
            args(N(3, 4), C(np.random.default_rng(1).random((3, 4)))),
            args(N(4), C(np.array([0.0, 1.0, 1.0, 0.0])), None, 2.5),
        ),
    ),
    OpInfo(
        "kl_div",
        F.kl_div,
        fixed(
            args(N(3, 4), C(np.random.default_rng(2).dirichlet(np.ones(4), 3)), "batchmean"),
            args(N(3, 4), N(3, 4), "sum", True),
        ),
    ),
    OpInfo(
        "cross_entropy",
        F.cross_entropy,
        fixed(
            args(N(4, 3), np.array([0, 2, 1, 2])),
            args(N(4, 3), np.array([0, 2, -100, 1]), N(3), -100, "mean", 0.1),
            args(N(2, 3, 2), np.array([[0, 2], [1, 1]]), None, -100, "sum"),
            args(
                N(3, 4),
                C(np.random.default_rng(3).dirichlet(np.ones(4), 3)),
                None,
                -100,
                "mean",
                0.2,
            ),
        ),
    ),
    OpInfo("nll_loss", F.nll_loss, fixed(args(N(4, 3), np.array([1, 0, 2, 2])))),
    # gradient checkpointing (first order only: the recomputation is detached)
    OpInfo(
        "checkpoint",
        lambda x, w: checkpoint(lambda a, b: sp.tanh(a @ b) * a.sum(), x, w),
        fixed(args(N(2, 3), N(3, 3))),
        second_order=False,
    ),
]


OPS_BY_NAME = {op.name: op for op in OPS}
