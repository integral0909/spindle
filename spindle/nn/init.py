"""Parameter initialisation. Every function writes in place and returns the tensor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spindle import random as _random
from spindle._tensor import Tensor


def _write(t: Tensor, values: Any) -> Tensor:
    np.copyto(t._data, np.asarray(values), casting="unsafe")
    t._version.value += 1
    return t


def _rng(generator: _random.Generator | None) -> np.random.Generator:
    return (generator or _random.default_generator).np


def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    """Recommended gain for an activation (same values as common frameworks)."""
    linear = {"linear", "conv1d", "conv2d", "sigmoid", "identity"}
    if nonlinearity in linear:
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else param
        return math.sqrt(2.0 / (1 + slope**2))
    if nonlinearity == "selu":
        return 3.0 / 4
    raise ValueError(f"unsupported nonlinearity {nonlinearity!r}")


def fan_in_and_out(t: Tensor) -> tuple[int, int]:
    if t.ndim < 2:
        raise ValueError("fan in and fan out need at least 2 dimensions")
    receptive = int(np.prod(t.shape[2:])) if t.ndim > 2 else 1
    return t.shape[1] * receptive, t.shape[0] * receptive


def uniform_(
    t: Tensor, a: float = 0.0, b: float = 1.0, generator: _random.Generator | None = None
) -> Tensor:
    return _write(t, _rng(generator).uniform(a, b, t.shape))


def normal_(
    t: Tensor, mean: float = 0.0, std: float = 1.0, generator: _random.Generator | None = None
) -> Tensor:
    return _write(t, _rng(generator).normal(mean, std, t.shape))


def trunc_normal_(
    t: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
    generator: _random.Generator | None = None,
) -> Tensor:
    """Normal samples redrawn until they fall in [a, b]."""
    rng = _rng(generator)
    out = rng.normal(mean, std, t.shape)
    bad = (out < a) | (out > b)
    while np.any(bad):
        out[bad] = rng.normal(mean, std, int(bad.sum()))
        bad = (out < a) | (out > b)
    return _write(t, out)


def constant_(t: Tensor, value: float) -> Tensor:
    return _write(t, np.full(t.shape, value))


def zeros_(t: Tensor) -> Tensor:
    return constant_(t, 0.0)


def ones_(t: Tensor) -> Tensor:
    return constant_(t, 1.0)


def eye_(t: Tensor) -> Tensor:
    if t.ndim != 2:
        raise ValueError("eye_ needs a 2-D tensor")
    return _write(t, np.eye(t.shape[0], t.shape[1]))


def xavier_uniform_(
    t: Tensor, gain: float = 1.0, generator: _random.Generator | None = None
) -> Tensor:
    fi, fo = fan_in_and_out(t)
    bound = gain * math.sqrt(6.0 / (fi + fo))
    return uniform_(t, -bound, bound, generator)


def xavier_normal_(
    t: Tensor, gain: float = 1.0, generator: _random.Generator | None = None
) -> Tensor:
    fi, fo = fan_in_and_out(t)
    return normal_(t, 0.0, gain * math.sqrt(2.0 / (fi + fo)), generator)


def _fan(t: Tensor, mode: str) -> int:
    fi, fo = fan_in_and_out(t)
    if mode == "fan_in":
        return fi
    if mode == "fan_out":
        return fo
    raise ValueError("mode must be 'fan_in' or 'fan_out'")


def kaiming_uniform_(
    t: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: _random.Generator | None = None,
) -> Tensor:
    gain = calculate_gain(nonlinearity, a)
    bound = gain * math.sqrt(3.0 / _fan(t, mode))
    return uniform_(t, -bound, bound, generator)


def kaiming_normal_(
    t: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: _random.Generator | None = None,
) -> Tensor:
    gain = calculate_gain(nonlinearity, a)
    return normal_(t, 0.0, gain / math.sqrt(_fan(t, mode)), generator)


def orthogonal_(t: Tensor, gain: float = 1.0, generator: _random.Generator | None = None) -> Tensor:
    """Fill with a (semi) orthogonal matrix from the QR decomposition of a normal sample."""
    if t.ndim < 2:
        raise ValueError("orthogonal_ needs at least 2 dimensions")
    rows = t.shape[0]
    cols = int(np.prod(t.shape[1:]))
    flat = _rng(generator).standard_normal((max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(flat)
    q = q * np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return _write(t, gain * q[:rows, :cols].reshape(t.shape))
