"""Reverse-mode engine.

The engine walks the graph of :class:`Node` objects from the outputs back to
the leaves. Nodes are run once all their consumers have passed gradients to
them, so each node sees the full sum of its incoming gradients.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from spindle.autograd.function import AccumulateGrad, Node, edge_of
from spindle.autograd.grad_mode import no_grad, set_grad_enabled

if TYPE_CHECKING:
    from spindle._tensor import Tensor


def _root_grads(
    outputs: Sequence[Tensor], grad_outputs: Sequence[Tensor | None] | None
) -> list[Tensor]:
    from spindle._tensor import Tensor

    if grad_outputs is None:
        grad_outputs = [None] * len(outputs)
    if len(grad_outputs) != len(outputs):
        raise ValueError("grad_outputs must have one entry per output")
    res: list[Tensor] = []
    for out, g in zip(outputs, grad_outputs):
        if g is None:
            if out.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            g = Tensor._wrap(np.ones(out.shape, dtype=out._data.dtype))
        elif not isinstance(g, Tensor):
            g = Tensor(g, dtype=out.dtype)
        if tuple(g.shape) != tuple(out.shape):
            raise ValueError(f"grad shape {g.shape} does not match output shape {out.shape}")
        res.append(g)
    return res


def _collect(roots: list[Node]) -> tuple[dict[Node, int], list[Node]]:
    """Count incoming edges for every node reachable from ``roots``."""
    deps: dict[Node, int] = {}
    seen: set[int] = set()
    order: list[Node] = []
    stack = list(roots)
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        order.append(node)
        for nxt in node.next_edges:
            if nxt is None:
                continue
            deps[nxt] = deps.get(nxt, 0) + 1
            if id(nxt) not in seen:
                stack.append(nxt)
    return deps, order


def _needed(order: list[Node], targets: set[Node]) -> set[Node]:
    """Return nodes from which some target can be reached."""
    reach: dict[Node, bool] = {}

    def visit(start: Node) -> bool:
        stack: list[tuple[Node, int]] = [(start, 0)]
        while stack:
            node, i = stack.pop()
            if i == 0 and node in reach:
                continue
            edges = node.next_edges
            if i < len(edges):
                stack.append((node, i + 1))
                nxt = edges[i]
                if nxt is not None and nxt not in reach:
                    stack.append((nxt, 0))
                continue
            reach[node] = node in targets or any(
                e is not None and reach.get(e, False) for e in node.next_edges
            )
        return reach[start]

    for n in order:
        visit(n)
    return {n for n, ok in reach.items() if ok}


def run_backward(
    outputs: Sequence[Tensor],
    grad_outputs: Sequence[Tensor | None] | None,
    retain_graph: bool,
    create_graph: bool,
    inputs: Sequence[Tensor] | None,
    accumulate: bool,
    allow_unused: bool = False,
) -> list[Tensor | None]:
    """Run the backward pass.

    With ``accumulate=True`` gradients are added into ``.grad`` of the leaves
    (restricted to ``inputs`` when given). With ``accumulate=False`` the
    gradients of ``inputs`` are returned and no ``.grad`` is touched.
    """
    roots_t = list(outputs)
    for i, t in enumerate(roots_t):
        if not t.requires_grad:
            raise RuntimeError(f"element {i} of tensors does not require grad and has no grad_fn")
    grads = _root_grads(roots_t, grad_outputs)
    root_nodes = [edge_of(t) for t in roots_t]

    buffers: dict[Node, Tensor] = {}
    for node, g in zip(root_nodes, grads):
        buffers[node] = buffers[node] + g if node in buffers else g

    deps, order = _collect(root_nodes)

    capture: dict[Node, list[int]] = {}
    targets: set[Node] | None = None
    if inputs is not None:
        targets = set()
        for i, t in enumerate(inputs):
            if not t.requires_grad:
                raise RuntimeError(f"input {i} does not require grad")
            n = edge_of(t)
            targets.add(n)
            capture.setdefault(n, []).append(i)
    needed = _needed(order, targets) if targets is not None else None
    captured: list[Tensor | None] = [None] * (len(inputs) if inputs is not None else 0)

    ready = [n for n in dict.fromkeys(root_nodes) if deps.get(n, 0) == 0]
    executed: list[Node] = []
    while ready:
        node = ready.pop()
        grad = buffers.pop(node, None)
        if grad is not None:
            for hook in node.pre_hooks:
                with set_grad_enabled(create_graph):
                    new = hook(grad)
                if new is not None:
                    grad = new
            if node.retained is not None:
                t = node.retained()
                if t is not None:
                    t.grad = grad if create_graph else grad.detach()
        if node in capture and not accumulate:
            if grad is not None:
                for i in capture[node]:
                    captured[i] = grad
        is_acc = isinstance(node, AccumulateGrad)
        if is_acc:
            assert isinstance(node, AccumulateGrad)
            if accumulate and grad is not None and (targets is None or node in targets):
                _accumulate(node, grad, create_graph)
            continue
        if accumulate and node in capture and grad is not None and inputs is not None:
            for i in capture[node]:
                t = inputs[i]
                g_acc = grad if create_graph else grad.detach()
                t.grad = g_acc if t.grad is None else t.grad + g_acc
        run = needed is None or node in needed
        if not run:
            continue
        in_grads: list[Tensor | None]
        if grad is None:
            in_grads = [None] * len(node.next_edges)
        else:
            with set_grad_enabled(create_graph):
                in_grads = node.apply(grad)
            executed.append(node)
        for nxt, gi in zip(node.next_edges, in_grads):
            if nxt is None:
                continue
            if gi is not None:
                gi = _conform(gi, nxt)
                if nxt in buffers:
                    with set_grad_enabled(create_graph):
                        buffers[nxt] = buffers[nxt] + gi
                else:
                    buffers[nxt] = gi
            deps[nxt] -= 1
            if deps[nxt] == 0:
                ready.append(nxt)
    if not retain_graph:
        for node in executed:
            node.release()
    if not accumulate and inputs is not None:
        for i, gc in enumerate(captured):
            if gc is None and not allow_unused:
                raise RuntimeError(
                    f"input {i} was not used in the graph; pass allow_unused=True to allow this"
                )
    return captured


def _conform(g: Tensor, node: Node) -> Tensor:
    if tuple(g.shape) != tuple(node.shape):
        raise RuntimeError(
            f"{node.name()} received a gradient of shape {tuple(g.shape)}, "
            f"expected {tuple(node.shape)}"
        )
    if g._data.dtype != node.dtype:
        g = g.astype(node.dtype)
    return g


def _accumulate(node: AccumulateGrad, grad: Tensor, create_graph: bool) -> None:
    var = node.variable
    if not create_graph:
        grad = grad.detach()
    if var.grad is None:
        if not create_graph:
            with no_grad():
                grad = grad.clone() if grad._base is not None else grad
        var.grad = grad
    else:
        with set_grad_enabled(create_graph):
            var.grad = var.grad + grad


def backward(
    tensors: Tensor | Sequence[Tensor],
    grad_tensors: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    inputs: Sequence[Tensor] | None = None,
) -> None:
    """Accumulate gradients of ``tensors`` into the ``.grad`` of graph leaves."""
    from spindle._tensor import Tensor

    outs = [tensors] if isinstance(tensors, Tensor) else list(tensors)
    gts: list[Tensor | None] | None
    if grad_tensors is None:
        gts = None
    elif isinstance(grad_tensors, Tensor):
        gts = [grad_tensors]
    else:
        gts = list(grad_tensors)
    if retain_graph is None:
        retain_graph = create_graph
    run_backward(outs, gts, retain_graph, create_graph, inputs, accumulate=True)


def grad(
    outputs: Tensor | Sequence[Tensor],
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Tensor | None, ...]:
    """Return the gradients of ``outputs`` with respect to ``inputs``.

    Nothing is written to ``.grad``. With ``create_graph=True`` the result is
    itself differentiable.
    """
    from spindle._tensor import Tensor

    outs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    ins = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    gos: list[Tensor | None] | None
    if grad_outputs is None:
        gos = None
    elif isinstance(grad_outputs, Tensor):
        gos = [grad_outputs]
    else:
        gos = list(grad_outputs)
    if retain_graph is None:
        retain_graph = create_graph
    res = run_backward(
        outs, gos, retain_graph, create_graph, ins, accumulate=False, allow_unused=allow_unused
    )
    return tuple(res)
