"""Gradient checkpointing: trade compute for memory.

``checkpoint(fn, *args)`` runs ``fn`` without recording a graph. During the
backward pass ``fn`` runs again with recording on and the gradient flows
through the recomputed graph. The random generator state is restored before
recomputing so dropout masks match.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spindle import random as _random
from spindle._tensor import Tensor
from spindle._typing import Array
from spindle.autograd.engine import run_backward
from spindle.autograd.function import Context, Function
from spindle.autograd.grad_mode import enable_grad, is_grad_enabled, no_grad


class Checkpoint(Function):
    @staticmethod
    def forward(ctx: Context, *arrays: Any, fn: Callable[..., Tensor] | None = None) -> Array:
        assert fn is not None
        ctx.fn = fn
        ctx.rng_state = _random.get_rng_state()
        ctx.save_inputs(*[i for i, a in enumerate(ctx.inputs) if isinstance(a, Tensor)])
        with no_grad():
            out = fn(*ctx.inputs)
        if not isinstance(out, Tensor):
            raise TypeError("checkpointed functions must return a single tensor")
        return out._data

    @staticmethod
    def backward(ctx: Context, g: Tensor) -> tuple[Tensor | None, ...]:
        saved = iter(ctx.saved_inputs)
        args: list[Any] = []
        fresh: list[Tensor] = []
        for a in ctx.inputs:
            if isinstance(a, Tensor):
                t = next(saved)
                d = t.detach()
                if t.requires_grad:
                    d.requires_grad_(True)
                    fresh.append(d)
                args.append(d)
            else:
                args.append(a)
        create = is_grad_enabled()
        current = _random.get_rng_state()
        _random.set_rng_state(ctx.rng_state)
        try:
            with enable_grad():
                out = ctx.fn(*args)
        finally:
            _random.set_rng_state(current)
        if out.requires_grad:
            run_backward([out], [g], False, create, None, accumulate=True)
        grads: list[Tensor | None] = []
        for a, arg in zip(ctx.inputs, args):
            if isinstance(a, Tensor) and isinstance(arg, Tensor) and any(arg is f for f in fresh):
                grads.append(arg.grad)
            else:
                grads.append(None)
        return tuple(grads)


def checkpoint(fn: Callable[..., Tensor], *args: Any) -> Tensor:
    """Run ``fn(*args)`` without storing intermediate activations."""
    if not is_grad_enabled():
        return fn(*args)
    return Checkpoint.apply(*args, fn=fn)
