"""Graph passes: dead code elimination, constant folding, common
subexpression elimination, elementwise fusion and memory planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spindle.autograd.function import Context
from spindle.compiler.ir import Graph, Node, Ref


def dead_code_elimination(g: Graph) -> int:
    """Drop nodes whose values never reach an output. Returns the count removed."""
    live = set(g.outputs)
    for n in reversed(g.nodes):
        if n.id in live:
            live.update(n.refs())
    before = len(g.nodes)
    g.nodes = [n for n in g.nodes if n.id in live or n.kind == "input"]
    return before - len(g.nodes)


def run_call(n: Node, values: dict[int, Any]) -> Any:
    """Evaluate a call node given the arrays of its inputs."""
    args = [values[a.id] if isinstance(a, Ref) else a for a in n.args]
    ctx = Context()
    return np.asarray(n.fn.forward(ctx, *args, **n.kwargs))


def constant_folding(g: Graph, max_elements: int = 1 << 20) -> int:
    """Evaluate calls whose inputs are all constants. Returns the count folded."""
    consts: dict[int, Any] = {n.id: n.value for n in g.nodes if n.kind == "const"}
    folded = 0
    for n in g.nodes:
        if n.kind != "call" or not n.fn.pure:
            continue
        refs = n.refs()
        if not all(r in consts for r in refs):
            continue
        if int(np.prod(n.shape)) > max_elements:
            continue
        value = np.array(run_call(n, consts), copy=True)
        n.kind, n.value, n.fn, n.args, n.kwargs = "const", value, None, (), {}
        consts[n.id] = value
        folded += 1
    return folded


def _key(x: Any) -> Any:
    """A hashable key that tells apart values that compare equal across types."""
    if isinstance(x, Ref):
        return ("ref", x.id)
    if isinstance(x, np.ndarray):
        return ("arr", x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, tuple | list):
        return (type(x).__name__, tuple(_key(v) for v in x))
    if isinstance(x, dict):
        return ("dict", tuple(sorted((k, _key(v)) for k, v in x.items())))
    if isinstance(x, slice):
        return ("slice", _key(x.start), _key(x.stop), _key(x.step))
    if isinstance(x, float) and x != x:
        return ("nan",)
    if isinstance(x, np.dtype):
        return ("dtype", x.str)
    if isinstance(x, bool | int | float | str | type(None) | type(Ellipsis)):
        return (type(x).__name__, x)
    try:
        hash(x)
        return ("obj", type(x).__name__, x)
    except TypeError:
        return ("id", id(x))


def common_subexpression_elimination(g: Graph) -> int:
    """Merge nodes that compute the same thing. Returns the count removed."""
    replace: dict[int, int] = {}
    seen: dict[Any, int] = {}
    out_nodes = []
    for n in g.nodes:
        if replace:
            n.args = tuple(
                Ref(replace.get(a.id, a.id)) if isinstance(a, Ref) else a for a in n.args
            )
        key: Any = None
        if n.kind == "call" and n.fn.pure:
            key = ("call", n.fn, _key(n.args), _key(n.kwargs))
        elif n.kind == "const" and n.value is not None and n.value.size <= 4096:
            key = ("const", _key(n.value))
        elif n.kind == "param":
            key = ("param", id(n.tensor))
        if key is not None and key in seen:
            replace[n.id] = seen[key]
            continue
        if key is not None:
            seen[key] = n.id
        out_nodes.append(n)
    g.nodes = out_nodes
    g.outputs = [replace.get(o, o) for o in g.outputs]
    return len(replace)


def _fusible(n: Node) -> bool:
    return n.kind == "call" and bool(n.fn.elementwise) and bool(n.fn.pure)


def fuse_elementwise(g: Graph) -> int:
    """Group chains of elementwise ops into fused nodes. Returns groups made.

    A producer joins its consumer's group when the consumer is its only user
    and both have the same output shape. Groups are emitted at the position of
    their last member, which is valid because no member value escapes.
    """
    users = g.users()
    group_of: dict[int, list[Node]] = {}
    for n in g.nodes:
        if not _fusible(n):
            continue
        merged: list[Node] = []
        for r in n.refs():
            grp = group_of.get(r)
            if grp is None or grp is merged:
                continue
            if len(users.get(r, [])) != 1 or grp[-1].id != r or grp[-1].shape != n.shape:
                continue
            if any(m in merged for m in grp):
                continue
            merged = merged + grp if merged else list(grp)
        merged.append(n)
        merged.sort(key=lambda m: m.id)
        for m in merged:
            group_of[m.id] = merged
    groups: dict[int, list[Node]] = {}
    for grp in group_of.values():
        if len(grp) >= 2:
            groups[grp[-1].id] = grp
    if not groups:
        return 0
    member_ids = {m.id for grp in groups.values() for m in grp}
    new_nodes: list[Node] = []
    for n in g.nodes:
        if n.id in groups:
            grp = groups[n.id]
            inner = {m.id for m in grp}
            ext: list[int] = []
            for m in grp:
                for r in m.refs():
                    if r not in inner and r not in ext:
                        ext.append(r)
            new_nodes.append(
                Node(
                    n.id,
                    "fused",
                    n.shape,
                    n.dtype,
                    args=tuple(Ref(r) for r in ext),
                    members=grp,
                )
            )
        elif n.id not in member_ids:
            new_nodes.append(n)
    g.nodes = new_nodes
    return len(groups)


@dataclass
class MemoryPlan:
    """Assignment of reusable buffers to values whose kernels accept ``out=``."""

    buffer_of: dict[int, int] = field(default_factory=dict)
    buffers: list[tuple[tuple[int, ...], Any]] = field(default_factory=list)
    planned_bytes: int = 0
    allocated_bytes: int = 0

    def summary(self) -> str:
        return (
            f"{len(self.buffer_of)} values in {len(self.buffers)} buffers, "
            f"{self.planned_bytes} bytes requested, {self.allocated_bytes} bytes allocated"
        )


def supports_out(n: Node) -> bool:
    if n.kind == "fused":
        return True
    if n.kind != "call":
        return False
    from spindle.ops.linalg import Matmul

    return n.fn.ufunc is not None or n.fn is Matmul


def plan_memory(g: Graph) -> MemoryPlan:
    """Reuse buffers between values whose lifetimes do not overlap.

    Views extend the lifetime of the storage they point into. Values that are
    graph outputs, or that a returned view points into, get fresh memory.
    """
    plan = MemoryPlan()
    root: dict[int, int] = {}
    for n in g.nodes:
        root[n.id] = n.id
        if n.kind == "call" and n.fn.is_view and n.args and isinstance(n.args[0], Ref):
            root[n.id] = root[n.args[0].id]
    order = {n.id: i for i, n in enumerate(g.nodes)}
    last_use: dict[int, int] = {}
    for n in g.nodes:
        for r in n.refs():
            rr = root[r]
            last_use[rr] = max(last_use.get(rr, -1), order[n.id])
    escaping = {root[o] for o in g.outputs}
    free: dict[tuple[tuple[int, ...], str], list[int]] = {}
    releases: dict[int, list[int]] = {}
    for i, n in enumerate(g.nodes):
        for b in releases.pop(i, []):
            shape, dt = plan.buffers[b]
            free.setdefault((shape, np.dtype(dt).str), []).append(b)
        if not supports_out(n) or n.id in escaping or n.id not in last_use:
            continue
        nbytes = int(np.prod(n.shape)) * n.dtype.itemsize
        if nbytes == 0:
            continue
        key = (n.shape, n.dtype.str)
        pool = free.get(key)
        if pool:
            b = pool.pop()
        else:
            b = len(plan.buffers)
            plan.buffers.append((n.shape, n.dtype))
            plan.allocated_bytes += nbytes
        plan.buffer_of[n.id] = b
        plan.planned_bytes += nbytes
        # The buffer becomes free after the last node that reads this value
        # (or any view of it) has run.
        releases.setdefault(last_use[n.id] + 1, []).append(b)
    return plan
