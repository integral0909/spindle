"""Graph IR produced by tracing.

A graph is a list of nodes in execution order. Every node produces exactly
one value, identified by the node's ``id``. Node kinds:

``input``  positional argument number ``index`` of the traced function
``param``  a tensor read by reference at run time (module parameters, leaves)
``const``  an array captured by value at trace time
``call``   an op (a Function subclass) applied to values and Python constants
``fused``  a group of elementwise calls compiled into one Python function
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array


@dataclass(frozen=True)
class Ref:
    """A reference to the value produced by node ``id``."""

    id: int


@dataclass
class Node:
    id: int
    kind: str
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    fn: Any = None
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    index: int = -1
    tensor: Tensor | None = None
    value: Array | None = None
    # For fused nodes: the member call nodes in execution order.
    members: list[Node] = field(default_factory=list)
    source: str = ""

    def refs(self) -> list[int]:
        return [a.id for a in self.args if isinstance(a, Ref)]

    def label(self) -> str:
        if self.kind == "call":
            return str(self.fn.__name__)
        if self.kind == "fused":
            return "Fused[" + ",".join(m.fn.__name__ for m in self.members) + "]"
        return self.kind


@dataclass
class Graph:
    nodes: list[Node]
    outputs: list[int]
    output_structure: Any = None
    n_inputs: int = 0

    def by_id(self) -> dict[int, Node]:
        return {n.id: n for n in self.nodes}

    def users(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for r in n.refs():
                out.setdefault(r, []).append(n.id)
        for o in self.outputs:
            out.setdefault(o, []).append(-1)
        return out

    def count(self, kind: str | None = None) -> int:
        if kind is None:
            return len(self.nodes)
        return sum(1 for n in self.nodes if n.kind == kind)

    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n in self.nodes:
            key = n.label() if n.kind in ("call", "fused") else n.kind
            counts[key] = counts.get(key, 0) + 1
        return counts

    def pretty(self) -> str:
        """Readable listing of the graph."""
        lines = []
        for n in self.nodes:
            args = ", ".join(f"%{a.id}" if isinstance(a, Ref) else _short(a) for a in n.args)
            kw = ", ".join(f"{k}={_short(v)}" for k, v in n.kwargs.items())
            extra = (
                f"({args}{', ' if args and kw else ''}{kw})"
                if n.kind != "input"
                else (f"[{n.index}]")
            )
            lines.append(f"%{n.id} = {n.label()}{extra} : {n.dtype}{list(n.shape)}")
        lines.append("return " + ", ".join(f"%{o}" for o in self.outputs))
        return "\n".join(lines)


def _short(v: Any) -> str:
    if isinstance(v, np.ndarray):
        return f"array{list(v.shape)}"
    if callable(v) and not isinstance(v, type):
        return getattr(v, "__name__", "fn")
    if isinstance(v, tuple) and any(isinstance(x, np.ndarray) for x in v):
        return "(" + ", ".join(_short(x) for x in v) + ")"
    return repr(v)
