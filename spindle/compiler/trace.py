"""Record the ops a function runs into a :class:`Graph`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle.autograd.function import Function, hooks
from spindle.compiler.ir import Graph, Node, Ref


class Tracer:
    """Collects nodes while a function runs eagerly on real data."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.map: dict[int, int] = {}
        self.keep: list[Tensor] = []

    def _new(self, kind: str, t: Tensor, **kw: Any) -> int:
        nid = len(self.nodes)
        self.nodes.append(Node(nid, kind, t.shape, t._data.dtype, **kw))
        self.map[id(t)] = nid
        self.keep.append(t)
        return nid

    def add_input(self, t: Tensor, index: int) -> None:
        self._new("input", t, index=index)

    def value_of(self, t: Tensor) -> int:
        nid = self.map.get(id(t))
        if nid is not None:
            return nid
        from spindle.nn.parameter import Parameter

        if isinstance(t, Parameter) or (t.requires_grad and t.grad_fn is None):
            return self._new("param", t, tensor=t)
        return self._new("const", t, value=np.array(t._data, copy=True))

    def record(
        self, fn: type[Function], args: tuple[Any, ...], kwargs: dict[str, Any], out: Tensor
    ) -> None:
        refs = tuple(Ref(self.value_of(a)) if isinstance(a, Tensor) else a for a in args)
        self._new("call", out, fn=fn, args=refs, kwargs=dict(kwargs))

    def alias(self, new: Tensor, src: Tensor) -> None:
        """``new`` holds the same value as ``src`` (detach and similar)."""
        self.map[id(new)] = self.value_of(src)
        self.keep.append(new)

    def inplace(self, target: Tensor, new: Tensor) -> None:
        if target._base is not None:
            raise NotImplementedError("in-place writes to views are not supported while tracing")
        self.map[id(target)] = self.value_of(new)
        self.keep.append(target)


def _flatten(obj: Any, out: list[Tensor]) -> Any:
    if isinstance(obj, Tensor):
        out.append(obj)
        return len(out) - 1
    if isinstance(obj, tuple | list):
        return (type(obj).__name__, [_flatten(o, out) for o in obj])
    raise TypeError(f"traced functions must return tensors or tuples/lists of them, got {obj!r}")


def unflatten(structure: Any, values: list[Tensor]) -> Any:
    if isinstance(structure, int):
        return values[structure]
    kind, items = structure
    seq = [unflatten(s, values) for s in items]
    return tuple(seq) if kind == "tuple" else seq


def trace(fn: Callable[..., Any], *args: Any) -> Graph:
    """Run ``fn`` on ``args`` and return the recorded graph.

    Tensor arguments become graph inputs. Python control flow is fixed at
    trace time, and random numbers drawn while tracing become constants.
    """
    if hooks.tracer is not None:
        raise RuntimeError("nested tracing is not supported")
    tracer = Tracer()
    proxies: list[Any] = []
    n_inputs = 0
    for a in args:
        if isinstance(a, Tensor):
            p = Tensor._wrap(a._data)
            if a.requires_grad:
                p.requires_grad_(True)
            tracer.add_input(p, n_inputs)
            n_inputs += 1
            proxies.append(p)
        else:
            proxies.append(a)
    hooks.tracer = tracer
    try:
        result = fn(*proxies)
    finally:
        hooks.tracer = None
    flat: list[Tensor] = []
    structure = _flatten(result, flat)
    outputs = [tracer.value_of(t) for t in flat]
    return Graph(tracer.nodes, outputs, structure, n_inputs)
