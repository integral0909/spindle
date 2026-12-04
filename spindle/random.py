"""Seeded random number generation.

All random tensors come from a :class:`Generator`. The module level generator
is reset with :func:`manual_seed`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor


class Generator:
    """A seeded source of random numbers (PCG64 underneath)."""

    def __init__(self, seed: int = 0) -> None:
        self.manual_seed(seed)

    def manual_seed(self, seed: int) -> Generator:
        self.seed = int(seed)
        self.np = np.random.Generator(np.random.PCG64(self.seed))
        return self

    def get_state(self) -> dict[str, Any]:
        return dict(self.np.bit_generator.state)

    def set_state(self, state: dict[str, Any]) -> None:
        self.np.bit_generator.state = state


default_generator = Generator(0)


def manual_seed(seed: int) -> Generator:
    """Reseed the default generator."""
    return default_generator.manual_seed(seed)


def get_rng_state() -> dict[str, Any]:
    return default_generator.get_state()


def set_rng_state(state: dict[str, Any]) -> None:
    default_generator.set_state(state)


def _gen(generator: Generator | None) -> np.random.Generator:
    return (generator or default_generator).np


def _float(dtype: Any) -> np.dtype[Any]:
    d = _dtype.resolve(dtype) or _dtype.get_default_dtype()
    return d.np_dtype


def _shape(size: tuple[Any, ...]) -> tuple[int, ...]:
    if len(size) == 1 and isinstance(size[0], tuple | list):
        return tuple(int(s) for s in size[0])
    return tuple(int(s) for s in size)


def rand(
    *size: Any, dtype: Any = None, generator: Generator | None = None, requires_grad: bool = False
) -> Tensor:
    """Uniform samples in [0, 1)."""
    arr = _gen(generator).random(_shape(size)).astype(_float(dtype))
    return Tensor._wrap(arr).requires_grad_(requires_grad)


def randn(
    *size: Any, dtype: Any = None, generator: Generator | None = None, requires_grad: bool = False
) -> Tensor:
    """Standard normal samples."""
    arr = _gen(generator).standard_normal(_shape(size)).astype(_float(dtype))
    return Tensor._wrap(arr).requires_grad_(requires_grad)


def randint(
    low: int, high: int, size: Any, dtype: Any = None, generator: Generator | None = None
) -> Tensor:
    """Integers in [low, high)."""
    d = _dtype.resolve(dtype) or _dtype.int64
    shape = (int(size),) if isinstance(size, int) else tuple(int(s) for s in size)
    return Tensor._wrap(_gen(generator).integers(low, high, shape).astype(d.np_dtype))


def randperm(n: int, generator: Generator | None = None) -> Tensor:
    return Tensor._wrap(_gen(generator).permutation(n).astype(np.int64))


def uniform(
    shape: Any,
    low: float = 0.0,
    high: float = 1.0,
    dtype: Any = None,
    generator: Generator | None = None,
) -> Tensor:
    s = (int(shape),) if isinstance(shape, int) else tuple(int(v) for v in shape)
    arr = _gen(generator).uniform(low, high, s).astype(_float(dtype))
    return Tensor._wrap(arr)


def normal(
    shape: Any,
    mean: float = 0.0,
    std: float = 1.0,
    dtype: Any = None,
    generator: Generator | None = None,
) -> Tensor:
    s = (int(shape),) if isinstance(shape, int) else tuple(int(v) for v in shape)
    arr = _gen(generator).normal(mean, std, s).astype(_float(dtype))
    return Tensor._wrap(arr)


def bernoulli_mask(
    shape: Any, p_keep: float, dtype: Any = None, generator: Generator | None = None
) -> Tensor:
    s = tuple(int(v) for v in shape)
    arr = (_gen(generator).random(s) < p_keep).astype(_float(dtype))
    return Tensor._wrap(arr)


def rand_like(x: Tensor, generator: Generator | None = None) -> Tensor:
    return rand(*x.shape, dtype=x.dtype if x.dtype.is_floating else None, generator=generator)


def randn_like(x: Tensor, generator: Generator | None = None) -> Tensor:
    return randn(*x.shape, dtype=x.dtype if x.dtype.is_floating else None, generator=generator)
