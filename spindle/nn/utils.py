"""Gradient clipping and parameter vector helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from spindle._tensor import Tensor


def _grads(parameters: Iterable[Tensor] | Tensor) -> list[Tensor]:
    params = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    return [p for p in params if p.grad is not None]


def clip_grad_norm_(
    parameters: Iterable[Tensor] | Tensor,
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> float:
    """Scale gradients so their combined norm is at most ``max_norm``.

    Returns the norm before clipping.
    """
    ps = _grads(parameters)
    if not ps:
        return 0.0
    arrays = [np.asarray(p.grad._data, dtype=np.float64) for p in ps if p.grad is not None]
    if norm_type == math.inf:
        total = max(float(np.max(np.abs(a))) if a.size else 0.0 for a in arrays)
    else:
        total = float(sum(float(np.sum(np.abs(a) ** norm_type)) for a in arrays)) ** (
            1.0 / norm_type
        )
    if not math.isfinite(total):
        if error_if_nonfinite:
            raise RuntimeError(f"total gradient norm is {total}")
        return total
    coef = max_norm / (total + 1e-6)
    if coef < 1.0:
        for p in ps:
            assert p.grad is not None
            p.grad._data *= coef
            p.grad._version.value += 1
    return total


def clip_grad_value_(parameters: Iterable[Tensor] | Tensor, clip_value: float) -> None:
    """Clamp every gradient element to ``[-clip_value, clip_value]``."""
    for p in _grads(parameters):
        assert p.grad is not None
        np.clip(p.grad._data, -clip_value, clip_value, out=p.grad._data)
        p.grad._version.value += 1


def parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor:
    from spindle.ops.shape import cat, reshape

    return cat([reshape(p, (-1,)) for p in parameters], 0)


def vector_to_parameters(vec: Tensor, parameters: Iterable[Tensor]) -> None:
    """Copy consecutive slices of ``vec`` into the parameters (no graph)."""
    i = 0
    for p in parameters:
        n = p.numel()
        np.copyto(p._data, vec._data[i : i + n].reshape(p.shape), casting="unsafe")
        p._version.value += 1
        i += n
