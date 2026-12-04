"""Helpers shared by op implementations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Shape


def as_tensor(x: Any, like: Tensor | None = None) -> Tensor:
    """Wrap ``x`` as a tensor. Python scalars take the dtype of ``like``."""
    if isinstance(x, Tensor):
        return x
    if like is not None and isinstance(x, int | float | bool) and like._data.dtype.kind == "f":
        return Tensor._wrap(np.asarray(x, dtype=like._data.dtype))
    return Tensor(x)


def norm_dim(dim: int, ndim: int) -> int:
    """Turn a possibly negative dimension into a positive one."""
    if ndim == 0 and dim in (0, -1):
        return 0
    if not -ndim <= dim < ndim:
        raise IndexError(f"dimension {dim} out of range for a tensor with {ndim} dimensions")
    return dim % ndim


def norm_dims(dim: Any, ndim: int) -> tuple[int, ...]:
    """Normalise ``None``, an int or a sequence of ints into a sorted tuple."""
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, int):
        return (norm_dim(dim, ndim),)
    dims = tuple(sorted({norm_dim(int(d), ndim) for d in dim}))
    return dims


def unbroadcast(g: Tensor, shape: Shape) -> Tensor:
    """Sum ``g`` down to ``shape`` (the inverse of numpy broadcasting)."""
    if g.shape == tuple(shape):
        return g
    from spindle.ops.reduction import sum as _sum
    from spindle.ops.shape import reshape

    lead = g.ndim - len(shape)
    axes = list(range(lead))
    for i, s in enumerate(shape):
        if s == 1 and g.shape[lead + i] != 1:
            axes.append(lead + i)
    out = _sum(g, tuple(axes), keepdim=True) if axes else g
    return reshape(out, tuple(shape))


def expand_to(t: Tensor | None, shape: Shape, like: Tensor) -> Tensor:
    """Broadcast an optional tangent to ``shape``; None becomes zeros."""
    from spindle.ops.shape import expand

    if t is None:
        return Tensor._wrap(np.zeros(shape, dtype=like._data.dtype))
    if t.shape != tuple(shape):
        return expand(t, tuple(shape))
    return t


def add_opt(a: Tensor | None, b: Tensor | None) -> Tensor | None:
    """Add two optional tensors."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def shape_of(x: Any) -> Shape:
    return tuple(np.shape(x))


def int_tuple(xs: Sequence[Any]) -> tuple[int, ...]:
    return tuple(int(x) for x in xs)
