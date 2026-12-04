"""Every differentiable op class must be exercised by the op database."""

from __future__ import annotations

import numpy as np
from op_db import OPS, to_inputs

import spindle as sp
from spindle.autograd.function import OP_REGISTRY, hooks


def _exercise() -> set[str]:
    seen: set[str] = set()
    hooks.apply_log = seen
    try:
        for op in OPS:
            for args, kwargs in op.samples(np.random.default_rng(0)):
                inputs = to_inputs(args)
                res = op.fn(*inputs, **kwargs)
                outs = [res] if isinstance(res, sp.Tensor) else list(res)
                outs = [o for o in outs if o.requires_grad]
                diff = [x for x in inputs if isinstance(x, sp.Tensor) and x.requires_grad]
                if not outs:
                    continue
                total = sum(o.sum() for o in outs)
                grads = sp.grad(total, diff, create_graph=True, allow_unused=True)
                second = sum(g.sum() for g in grads if g is not None and g.requires_grad)
                if isinstance(second, sp.Tensor):
                    sp.grad(second, diff, allow_unused=True)
    finally:
        hooks.apply_log = None
    return seen


def test_every_differentiable_op_is_checked() -> None:
    seen = _exercise()
    expected = {
        cls.__name__
        for name, cls in OP_REGISTRY.items()
        if name.startswith("spindle.") and cls.differentiable
    }
    missing = sorted(expected - seen)
    assert not missing, f"ops without gradient checks: {missing}"


def test_registry_size() -> None:
    differentiable = [
        c for n, c in OP_REGISTRY.items() if n.startswith("spindle.") and c.differentiable
    ]
    # Primitive Function classes; composite ops in op_db add to the count.
    assert len(differentiable) >= 80
    assert len(OPS) >= 120
