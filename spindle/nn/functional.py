"""Stateless neural network functions: activations, layers and losses."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spindle import _dtype
from spindle import random as _random
from spindle._tensor import Tensor
from spindle.ops import (
    adaptive_avg_pool2d,
    avg_pool1d,
    avg_pool2d,
    batch_norm,
    conv1d,
    conv2d,
    elu,
    gelu,
    group_norm,
    hardsigmoid,
    hardswish,
    hardtanh,
    layer_norm,
    leaky_relu,
    log_softmax,
    logsigmoid,
    max_pool1d,
    max_pool2d,
    mish,
    one_hot,
    pad,
    relu,
    relu6,
    selu,
    sigmoid,
    silu,
    softmax,
    softplus,
    softsign,
    tanh,
    unfold,
)
from spindle.ops import elementwise as E
from spindle.ops import reduction as R
from spindle.ops import shape as S
from spindle.ops.indexing import gather, getitem
from spindle.ops.linalg import matmul

__all__ = [
    "adaptive_avg_pool2d",
    "avg_pool1d",
    "avg_pool2d",
    "batch_norm",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "conv1d",
    "conv2d",
    "cosine_similarity",
    "cross_entropy",
    "dropout",
    "elu",
    "embedding",
    "gelu",
    "group_norm",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
    "huber_loss",
    "kl_div",
    "l1_loss",
    "layer_norm",
    "leaky_relu",
    "linear",
    "log_softmax",
    "logsigmoid",
    "max_pool1d",
    "max_pool2d",
    "mish",
    "mse_loss",
    "nll_loss",
    "normalize",
    "one_hot",
    "pad",
    "relu",
    "relu6",
    "scaled_dot_product_attention",
    "selu",
    "sigmoid",
    "silu",
    "smooth_l1_loss",
    "softmax",
    "softplus",
    "softsign",
    "tanh",
    "unfold",
]


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x @ weight.T + bias`` with ``weight`` of shape (out, in)."""
    out = matmul(x, S.transpose(weight, 0, 1))
    if bias is not None:
        out = out + bias
    return out


def dropout(
    x: Tensor, p: float = 0.5, training: bool = True, generator: _random.Generator | None = None
) -> Tensor:
    """Zero elements with probability ``p`` and scale the rest by ``1/(1-p)``."""
    if not 0.0 <= p < 1.0:
        if p == 1.0 and training:
            return x * 0.0
        raise ValueError("dropout probability must be in [0, 1)")
    if not training or p == 0.0:
        return x
    mask = _random.bernoulli_mask(x.shape, 1.0 - p, dtype=x.dtype, generator=generator)
    return x * mask * (1.0 / (1.0 - p))


def embedding(indices: Any, weight: Tensor, padding_idx: int | None = None) -> Tensor:
    """Look up rows of ``weight``. Rows at ``padding_idx`` get no gradient."""
    idx = indices if isinstance(indices, Tensor) else Tensor(np.asarray(indices))
    out = getitem(weight, (idx,))
    if padding_idx is not None:
        keep = S.unsqueeze(E.cast(idx != padding_idx, weight.dtype), -1)
        out = out * keep + (out * (1.0 - keep)).detach()
    return out


def _reduce(loss: Tensor, reduction: str) -> Tensor:
    if reduction == "mean":
        return R.mean(loss)
    if reduction == "sum":
        return R.sum(loss)
    if reduction == "none":
        return loss
    raise ValueError(f"unknown reduction {reduction!r}")


def mse_loss(input: Tensor, target: Any, reduction: str = "mean") -> Tensor:
    d = input - target
    return _reduce(d * d, reduction)


def l1_loss(input: Tensor, target: Any, reduction: str = "mean") -> Tensor:
    return _reduce(E.abs(input - target), reduction)


def huber_loss(input: Tensor, target: Any, delta: float = 1.0, reduction: str = "mean") -> Tensor:
    d = E.abs(input - target)
    quad = E.minimum(d, delta)
    lin = d - quad
    return _reduce(0.5 * quad * quad + delta * lin, reduction)


def smooth_l1_loss(
    input: Tensor, target: Any, beta: float = 1.0, reduction: str = "mean"
) -> Tensor:
    if beta == 0.0:
        return l1_loss(input, target, reduction)
    return _reduce(huber_loss(input, target, beta, "none") / beta, reduction)


def _class_dim_last(x: Tensor) -> Tensor:
    """Move the class dimension (1) to the end and flatten the rest."""
    if x.ndim == 1:
        return S.unsqueeze(x, 0)
    if x.ndim > 2:
        x = S.movedim(x, 1, -1)
    return S.reshape(x, (-1, x.shape[-1]))


def nll_loss(
    log_probs: Tensor,
    target: Any,
    weight: Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> Tensor:
    """Negative log likelihood of class indices given log probabilities."""
    return cross_entropy(
        log_probs, target, weight, ignore_index, reduction, 0.0, _inputs_are_log_probs=True
    )


def cross_entropy(
    input: Tensor,
    target: Any,
    weight: Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
    _inputs_are_log_probs: bool = False,
) -> Tensor:
    """Cross entropy between logits ``(N, C, ...)`` and a target.

    The target is either class indices ``(N, ...)`` or class probabilities
    with the same shape as ``input``. ``label_smoothing`` mixes the target
    with a uniform distribution over the classes.
    """
    t = target if isinstance(target, Tensor) else Tensor(np.asarray(target))
    c = input.shape[1] if input.ndim > 1 else input.shape[0]
    logp = input if _inputs_are_log_probs else log_softmax(input, 1 if input.ndim > 1 else 0)
    lp = _class_dim_last(logp)
    w = weight if weight is not None else Tensor._wrap(np.ones((c,), dtype=input._data.dtype))
    eps = float(label_smoothing)
    if t.dtype.is_floating:
        probs = _class_dim_last(t)
        if eps > 0:
            probs = probs * (1.0 - eps) + eps / c
        per = -R.sum(lp * probs * w, -1)
        per = S.reshape(per, _batch_shape(input))
        if reduction == "mean":
            return R.sum(per) / per.numel() if per.numel() else R.sum(per)
        return _reduce(per, reduction)
    flat = S.reshape(t, (-1,))
    if flat.dtype != _dtype.int64:
        flat = E.cast(flat, _dtype.int64)
    valid = flat != ignore_index
    safe = E.where(valid, flat, 0)
    if np.any((safe._data < 0) | (safe._data >= c)):
        raise IndexError(f"target index out of range for {c} classes")
    picked = S.squeeze(gather(lp, 1, S.unsqueeze(safe, 1)), 1)
    validf = E.cast(valid, input.dtype)
    wt = getitem(w, (safe,)) * validf
    per = -picked * wt
    if eps > 0:
        smooth = -R.sum(lp * w, -1) / c
        per = per * (1.0 - eps) + smooth * validf * eps
    if reduction == "mean":
        return R.sum(per) / R.sum(wt)
    if reduction == "sum":
        return R.sum(per)
    if reduction == "none":
        return S.reshape(per, _batch_shape(input))
    raise ValueError(f"unknown reduction {reduction!r}")


def _batch_shape(input: Tensor) -> tuple[int, ...]:
    if input.ndim == 1:
        return ()
    return (input.shape[0],) + input.shape[2:]


def binary_cross_entropy(
    input: Tensor, target: Any, weight: Any = None, reduction: str = "mean"
) -> Tensor:
    """BCE on probabilities. Log values are clamped at -100 as is common."""
    t = target
    lo = E.clamp(E.log(input), -100.0, None)
    l1m = E.clamp(E.log(1.0 - input), -100.0, None)
    loss = -(t * lo + (1.0 - t) * l1m)
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def binary_cross_entropy_with_logits(
    input: Tensor,
    target: Any,
    weight: Any = None,
    pos_weight: Any = None,
    reduction: str = "mean",
) -> Tensor:
    """BCE on logits, computed with log-sigmoid for stability."""
    t = target
    if pos_weight is not None:
        loss = -(pos_weight * t * logsigmoid(input) + (1.0 - t) * logsigmoid(-input))
    else:
        loss = -(t * logsigmoid(input) + (1.0 - t) * logsigmoid(-input))
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def kl_div(
    input: Tensor, target: Tensor, reduction: str = "mean", log_target: bool = False
) -> Tensor:
    """KL divergence with ``input`` given as log probabilities."""
    if log_target:
        loss = E.exp(target) * (target - input)
    else:
        pos = target > 0
        safe = E.where(pos, target, 1.0)
        loss = E.where(pos, target * (E.log(safe) - input), 0.0)
    if reduction == "batchmean":
        return R.sum(loss) / input.shape[0]
    return _reduce(loss, reduction)


def normalize(x: Tensor, p: float = 2.0, dim: int = -1, eps: float = 1e-12) -> Tensor:
    n = R.norm(x, p, dim, keepdim=True)
    return x / E.maximum(n, eps)


def cosine_similarity(a: Tensor, b: Tensor, dim: int = -1, eps: float = 1e-8) -> Tensor:
    na = E.maximum(R.norm(a, 2, dim), eps)
    nb = E.maximum(R.norm(b, 2, dim), eps)
    return R.sum(a * b, dim) / (na * nb)


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = True,
    generator: _random.Generator | None = None,
) -> Tensor:
    """softmax(q k^T / sqrt(d) + mask) v.

    ``attn_mask`` is either a bool tensor (True means "may attend") or a float
    tensor added to the scores.
    """
    d = q.shape[-1]
    scores = matmul(q, S.transpose(k, -2, -1)) * (1.0 / math.sqrt(d))
    lq, lk = q.shape[-2], k.shape[-2]
    if is_causal:
        allowed = np.tril(np.ones((lq, lk), dtype=bool), k=lk - lq)
        scores = E.where(allowed, scores, -math.inf)
    if attn_mask is not None:
        if attn_mask.dtype.is_floating:
            scores = scores + attn_mask
        else:
            scores = E.where(attn_mask._data, scores, -math.inf)
    attn = softmax(scores, -1)
    if dropout_p > 0.0 and training:
        attn = dropout(attn, dropout_p, True, generator)
    return matmul(attn, v)
