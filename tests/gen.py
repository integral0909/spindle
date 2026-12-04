"""Small seeded generators for property tests (no external libraries)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

import spindle as sp


def seeds(n: int, base: int = 0) -> list[int]:
    return list(range(base, base + n))


def shape(rng: np.random.Generator, max_dims: int = 3, max_size: int = 4) -> tuple[int, ...]:
    nd = int(rng.integers(0, max_dims + 1))
    return tuple(int(rng.integers(1, max_size + 1)) for _ in range(nd))


def broadcast_pair(
    rng: np.random.Generator, max_dims: int = 3
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Two shapes that broadcast together (some dims set to 1 or dropped)."""
    full = shape(rng, max_dims)
    a, b = list(full), list(full)
    for s in (a, b):
        for i in range(len(s)):
            if rng.random() < 0.3:
                s[i] = 1
    da = int(rng.integers(0, len(a) + 1))
    db = int(rng.integers(0, len(b) + 1))
    return tuple(a[da:]) if rng.random() < 0.3 else tuple(a), (
        tuple(b[db:]) if rng.random() < 0.3 else tuple(b)
    )


# Unary ops that are safe on any real input, paired with numpy references.
SAFE_UNARY: list[tuple[str, Callable[[sp.Tensor], sp.Tensor], Callable[[Any], Any]]] = [
    ("tanh", sp.tanh, np.tanh),
    ("sin", sp.sin, np.sin),
    ("cos", sp.cos, np.cos),
    ("sigmoid", sp.sigmoid, lambda x: 1 / (1 + np.exp(-x))),
    ("softplus", sp.softplus, lambda x: np.logaddexp(0, x)),
    ("square", sp.square, np.square),
    ("exp_neg_sq", lambda t: sp.exp(-(t * t)), lambda x: np.exp(-x * x)),
    ("atan", sp.atan, np.arctan),
    ("silu", sp.silu, lambda x: x / (1 + np.exp(-x))),
]

SAFE_BINARY: list[tuple[str, Callable[[Any, Any], Any], Callable[[Any, Any], Any]]] = [
    ("add", sp.add, np.add),
    ("sub", sp.sub, np.subtract),
    ("mul", sp.mul, np.multiply),
    ("div_safe", lambda a, b: a / (1.5 + sp.tanh(b)), lambda a, b: a / (1.5 + np.tanh(b))),
    ("hypot", sp.hypot, np.hypot),
    ("logaddexp", sp.logaddexp, np.logaddexp),
]


class Expr:
    """A random expression tree over a fixed set of input leaves."""

    def __init__(self, rng: np.random.Generator, n_inputs: int, depth: int) -> None:
        self.rng = rng
        self.n_inputs = n_inputs
        self.tree = self._build(depth)

    def _build(self, depth: int) -> Any:
        rng = self.rng
        if depth == 0 or rng.random() < 0.2:
            return ("leaf", int(rng.integers(0, self.n_inputs)))
        if rng.random() < 0.5:
            k = int(rng.integers(0, len(SAFE_UNARY)))
            return ("u", k, self._build(depth - 1))
        k = int(rng.integers(0, len(SAFE_BINARY)))
        return ("b", k, self._build(depth - 1), self._build(depth - 1))

    def run(self, leaves: list[Any], spindle: bool) -> Any:
        def ev(node: Any) -> Any:
            if node[0] == "leaf":
                return leaves[node[1]]
            if node[0] == "u":
                _, f_sp, f_np = SAFE_UNARY[node[1]]
                return (f_sp if spindle else f_np)(ev(node[2]))
            _, f_sp, f_np = SAFE_BINARY[node[1]]
            return (f_sp if spindle else f_np)(ev(node[2]), ev(node[3]))

        return ev(self.tree)


def cases(n: int, base: int = 0) -> Iterator[np.random.Generator]:
    for s in seeds(n, base):
        yield np.random.default_rng(s)
