"""Forward-mode automatic differentiation with dual numbers.

Inside a :func:`dual_level` block a tensor can carry a tangent. Every op
propagates tangents next to its primal values, so one forward pass gives a
Jacobian-vector product.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spindle._tensor import Tensor

_levels: list[int] = []
_counter = [0]


def active_level() -> int:
    """Return the innermost active level, or -1 when forward AD is off."""
    return _levels[-1] if _levels else -1


@contextmanager
def dual_level() -> Iterator[int]:
    """Open a forward AD level. Tangents made inside it are dropped on exit."""
    _counter[0] += 1
    level = _counter[0]
    _levels.append(level)
    try:
        yield level
    finally:
        _levels.pop()


@contextmanager
def suspended() -> Iterator[None]:
    """Turn tangent propagation off (used while computing tangents)."""
    _levels.append(-1)
    try:
        yield
    finally:
        _levels.pop()


def make_dual(primal: Tensor, tangent: Tensor) -> Tensor:
    """Return a tensor equal to ``primal`` that carries ``tangent``."""
    if active_level() < 0:
        raise RuntimeError("make_dual must be called inside dual_level()")
    level = active_level()
    if tuple(primal.shape) != tuple(tangent.shape):
        raise ValueError(
            f"tangent shape {tuple(tangent.shape)} does not match primal {tuple(primal.shape)}"
        )
    if not primal.dtype.is_floating:
        raise TypeError("only floating tensors can carry tangents")
    with suspended():
        out = primal.view_as_self()
        tan = tangent.astype(primal.dtype)
    if out._tangents is None:
        out._tangents = {}
    out._tangents[level] = tan
    return out


def unpack_dual(t: Tensor) -> tuple[Tensor, Tensor | None]:
    """Split a dual tensor into (primal, tangent). The tangent may be None."""
    return t, t._get_tangent()
