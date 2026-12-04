"""Graph capture and a small optimising executor.

``spindle.compile(fn)`` traces ``fn`` on the first call (per input shape and
dtype), optimises the recorded graph and replays it as one generated Python
function over numpy arrays. Outputs carry no autograd history; to get
gradients, compute them inside ``fn`` (for example with ``spindle.grad``),
which records the backward ops into the same graph.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle.compiler.codegen import generate
from spindle.compiler.ir import Graph, Node, Ref
from spindle.compiler.passes import (
    MemoryPlan,
    common_subexpression_elimination,
    constant_folding,
    dead_code_elimination,
    fuse_elementwise,
    plan_memory,
)
from spindle.compiler.trace import trace, unflatten

__all__ = [
    "CompiledFunction",
    "Graph",
    "MemoryPlan",
    "Node",
    "Ref",
    "common_subexpression_elimination",
    "compile",
    "constant_folding",
    "dead_code_elimination",
    "fuse_elementwise",
    "plan_memory",
    "trace",
]


@dataclass
class CompileStats:
    traced_nodes: int = 0
    dce_removed: int = 0
    folded: int = 0
    cse_removed: int = 0
    fused_groups: int = 0
    final_nodes: int = 0
    memory: str = ""
    passes: dict[str, int] = field(default_factory=dict)


@dataclass
class _Entry:
    graph: Graph
    run: Callable[..., Any]
    source: str
    buffers: list[Any]
    stats: CompileStats
    copy_out: set[int]


class CompiledFunction:
    """A traced and optimised version of a function over tensors."""

    def __init__(
        self,
        fn: Callable[..., Any],
        fold: bool = True,
        cse: bool = True,
        fuse: bool = True,
        plan: bool = True,
    ) -> None:
        self.fn = fn
        self.options = {"fold": fold, "cse": cse, "fuse": fuse, "plan": plan}
        self._cache: dict[Any, _Entry] = {}

    def _signature(self, args: tuple[Any, ...]) -> Any:
        sig: list[Any] = []
        for a in args:
            if isinstance(a, Tensor):
                sig.append(("T", a.shape, a._data.dtype.str, a.requires_grad))
            else:
                sig.append(("P", repr(a)))
        return tuple(sig)

    def _build(self, args: tuple[Any, ...]) -> _Entry:
        g = trace(self.fn, *args)
        st = CompileStats(traced_nodes=len(g.nodes))
        st.dce_removed = dead_code_elimination(g)
        if self.options["fold"]:
            st.folded = constant_folding(g)
        if self.options["cse"]:
            st.cse_removed = common_subexpression_elimination(g)
        st.dce_removed += dead_code_elimination(g)
        if self.options["fuse"]:
            st.fused_groups = fuse_elementwise(g)
        plan = plan_memory(g) if self.options["plan"] else None
        run, src = generate(g, plan)
        buffers = [np.empty(s, dtype=d) for s, d in plan.buffers] if plan else []
        st.final_nodes = len(g.nodes)
        st.memory = plan.summary() if plan else "off"
        kinds = g.by_id()
        copy_out = {
            i for i, o in enumerate(g.outputs) if kinds[o].kind in ("const", "param", "input")
        }
        return _Entry(g, run, src, buffers, st, copy_out)

    def entry(self, *args: Any) -> _Entry:
        key = self._signature(args)
        e = self._cache.get(key)
        if e is None:
            e = self._build(args)
            self._cache[key] = e
        return e

    def graph(self, *args: Any) -> Graph:
        return self.entry(*args).graph

    def stats(self, *args: Any) -> CompileStats:
        return self.entry(*args).stats

    def source(self, *args: Any) -> str:
        return self.entry(*args).source

    def __call__(self, *args: Any) -> Any:
        e = self.entry(*args)
        inputs = [a._data for a in args if isinstance(a, Tensor)]
        outs = e.run(inputs, e.buffers)
        tensors = [
            Tensor._wrap(np.array(o, copy=True) if i in e.copy_out else np.asarray(o))
            for i, o in enumerate(outs)
        ]
        return unflatten(e.graph.output_structure, tensors)


def compile(fn: Callable[..., Any] | None = None, **options: Any) -> Any:
    """Compile ``fn``. Works as ``compile(fn)`` or as ``@compile(fuse=False)``."""
    if fn is None:
        return lambda f: CompiledFunction(f, **options)
    return CompiledFunction(fn, **options)
