"""Turn an optimised graph into one straight-line Python function."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spindle.autograd.function import Context
from spindle.compiler.ir import Graph, Node, Ref
from spindle.compiler.passes import MemoryPlan


def _kernel(n: Node) -> Callable[..., Any]:
    fn, kwargs = n.fn, n.kwargs
    ctx = Context()

    def run(*arrays: Any) -> Any:
        return np.asarray(fn.forward(ctx, *arrays, **kwargs))

    run.__name__ = f"k_{fn.__name__}"
    return run


class _Names:
    def __init__(self) -> None:
        self.ns: dict[str, Any] = {"np": np}
        self.count = 0

    def const(self, value: Any, prefix: str = "c") -> str:
        name = f"{prefix}{self.count}"
        self.count += 1
        self.ns[name] = value
        return name


def fused_source(n: Node, names: _Names) -> tuple[str, str]:
    """Return (function name, source) for a fused elementwise group."""
    fname = f"fused_{n.id}"
    params = [f"a{r.id}" for r in n.args if isinstance(r, Ref)]
    lines = [f"def {fname}({', '.join(params + ['out=None'])}):"]
    inner = {m.id for m in n.members}
    last_use: dict[int, int] = {}
    for i, m in enumerate(n.members):
        for r in m.refs():
            last_use[r] = i
    owned: set[int] = set()
    out_used = False
    var: dict[int, str] = {r.id: f"a{r.id}" for r in n.args if isinstance(r, Ref)}
    for i, m in enumerate(n.members):
        args: list[str] = []
        for a in m.args:
            if isinstance(a, Ref):
                args.append(var[a.id])
            else:
                args.append(names.const(a))
        target = None
        if m.fn.ufunc is not None and not m.kwargs and m.shape == n.shape and m.dtype == n.dtype:
            for a in m.args:
                if (
                    isinstance(a, Ref)
                    and a.id in owned
                    and last_use.get(a.id) == i
                    and a.id in inner
                ):
                    target = var[a.id]
                    owned.discard(a.id)
                    break
            if target is None and not out_used:
                target = "out"
                out_used = True
        name = f"t{m.id}"
        if m.fn.ufunc is not None and not m.kwargs:
            uf = names.const(m.fn.ufunc, "u")
            call = f"{uf}({', '.join(args)}" + (f", out={target})" if target else ")")
        else:
            k = names.const(_kernel(m), "k")
            call = f"{k}({', '.join(args)})"
        lines.append(f"    {name} = {call}")
        var[m.id] = name
        if m.shape == n.shape and m.dtype == n.dtype:
            owned.add(m.id)
    lines.append(f"    return t{n.members[-1].id}")
    return fname, "\n".join(lines)


def generate(g: Graph, plan: MemoryPlan | None) -> tuple[Callable[..., Any], str]:
    """Build ``run(inputs, buffers) -> list of arrays`` for the graph."""
    names = _Names()
    body: list[str] = []
    helpers: list[str] = []
    for n in g.nodes:
        v = f"v{n.id}"
        buf = None
        if plan is not None and n.id in plan.buffer_of:
            buf = f"B[{plan.buffer_of[n.id]}]"
        if n.kind == "input":
            body.append(f"    {v} = I[{n.index}]")
        elif n.kind == "param":
            t = names.const(n.tensor, "p")
            body.append(f"    {v} = {t}._data")
        elif n.kind == "const":
            c = names.const(n.value, "c")
            body.append(f"    {v} = {c}")
        elif n.kind == "fused":
            fname, src = fused_source(n, names)
            helpers.append(src)
            args = [f"v{r.id}" for r in n.args if isinstance(r, Ref)]
            if buf:
                args.append(f"out={buf}")
            body.append(f"    {v} = {fname}({', '.join(args)})")
        else:
            args = []
            for a in n.args:
                args.append(f"v{a.id}" if isinstance(a, Ref) else names.const(a))
            if n.fn.ufunc is not None and not n.kwargs:
                uf = names.const(n.fn.ufunc, "u")
                tail = f", out={buf})" if buf else ")"
                body.append(f"    {v} = {uf}({', '.join(args)}{tail}")
            elif buf and n.fn.__name__ == "Matmul":
                body.append(f"    {v} = np.matmul({', '.join(args)}, out={buf})")
            else:
                k = names.const(_kernel(n), "k")
                body.append(f"    {v} = {k}({', '.join(args)})")
    outs = ", ".join(f"v{o}" for o in g.outputs)
    body.append(f"    return [{outs}]")
    src = "\n\n".join(helpers + ["def run(I, B):\n" + "\n".join(body)])
    ns = names.ns
    exec(compile(src, "<spindle-compiled>", "exec"), ns)
    return ns["run"], src
