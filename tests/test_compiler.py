"""Graph capture, passes and compiled execution (captured == eager)."""

from __future__ import annotations

import numpy as np
import pytest

import spindle as sp
import spindle.nn.functional as F
from spindle import func
from spindle.compiler import (
    common_subexpression_elimination,
    constant_folding,
    dead_code_elimination,
    fuse_elementwise,
    plan_memory,
    trace,
)


def rnd(*shape, seed=0):
    return sp.tensor(np.random.default_rng(seed).standard_normal(shape))


def assert_same(a, b, rtol=1e-12):
    if isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y, rtol)
        return
    np.testing.assert_allclose(a.numpy(), b.detach().numpy(), rtol=rtol, atol=1e-12)


def test_trace_records_ops() -> None:
    g = trace(lambda x: (x * 2).sum(), rnd(3))
    labels = [n.label() for n in g.nodes]
    assert labels == ["input", "Mul", "Sum"]
    assert "Mul" in g.pretty()


def test_dead_code_elimination() -> None:
    def f(x):
        _unused = sp.exp(x) * 3
        return x + 1

    g = trace(f, rnd(3))
    assert dead_code_elimination(g) == 2
    assert [n.label() for n in g.nodes] == ["input", "Add"]


def test_constant_folding() -> None:
    def f(x):
        c = sp.tensor(np.arange(3.0)) * 2 + 1
        return x * sp.exp(c)

    g = trace(f, rnd(3))
    assert constant_folding(g) == 3
    dead_code_elimination(g)
    assert [n.label() for n in g.nodes] == ["input", "const", "Mul"]


def test_cse() -> None:
    def f(x):
        return sp.tanh(x * 2) + sp.tanh(x * 2)

    g = trace(f, rnd(3))
    assert common_subexpression_elimination(g) == 2
    dead_code_elimination(g)
    assert sorted(g.op_counts().items()) == [("Add", 1), ("Mul", 1), ("Tanh", 1), ("input", 1)]


def test_cse_keeps_different_scalars_apart() -> None:
    def f(x):
        return (x * 2) + (x * 2.5) + (x * True)

    g = trace(f, rnd(3))
    assert common_subexpression_elimination(g) == 0


def test_fusion_groups_chain() -> None:
    def f(x, y):
        return sp.exp(-(x * x)) * y + 1.0

    g = trace(f, rnd(4), rnd(4))
    assert fuse_elementwise(g) == 1
    fused = [n for n in g.nodes if n.kind == "fused"]
    assert [m.fn.__name__ for m in fused[0].members] == ["Mul", "Neg", "Exp", "Mul", "Add"]


def test_fusion_stops_at_shared_values() -> None:
    def f(x):
        a = sp.exp(x)
        return a * 2 + a.sum()

    g = trace(f, rnd(4))
    fuse_elementwise(g)
    # exp is used twice, so it is not folded into the Mul/Add group.
    assert any(n.kind == "call" and n.fn.__name__ == "Exp" for n in g.nodes)


def test_memory_plan_reuses_buffers() -> None:
    def f(x, w):
        h = x @ w
        h = sp.tanh(h)
        h = h @ w
        h = sp.tanh(h)
        h = h @ w
        return h.sum()

    g = trace(f, rnd(8, 8), rnd(8, 8, seed=1))
    plan = plan_memory(g)
    assert len(plan.buffer_of) == 5
    assert len(plan.buffers) < len(plan.buffer_of)
    assert plan.allocated_bytes < plan.planned_bytes


def test_outputs_are_not_overwritten_by_later_calls() -> None:
    @sp.compile
    def f(x):
        return sp.tanh(x * 2) + 1

    a = f(rnd(5))
    a_copy = a.numpy().copy()
    f(rnd(5, seed=3))
    np.testing.assert_array_equal(a.numpy(), a_copy)


def test_const_outputs_are_copied() -> None:
    @sp.compile
    def f(x):
        return x * 1.0, sp.tensor([1.0, 2.0]) * 2

    _, c = f(rnd(2))
    c.data[0] = 100.0
    _, c2 = f(rnd(2))
    assert c2.tolist() == [2.0, 4.0]


EAGER_CASES = {
    "elementwise": (lambda x: sp.gelu(x) * sp.sigmoid(x) - sp.softplus(-x), [(4, 5)]),
    "broadcast": (lambda x, y: (x + y) * (x - y) / (1.5 + sp.tanh(y)), [(3, 1, 4), (2, 4)]),
    "reductions": (lambda x: x.logsumexp(1) - x.mean(1) + x.var(0).sum(), [(4, 6)]),
    "softmax": (lambda x: F.softmax(x * 3, -1) @ x.T, [(5, 5)]),
    "indexing": (lambda x: x[1:, ::2] * x[[0, 0, 2]].sum(0)[::2], [(4, 6)]),
    "shape": (lambda x: sp.cat([x.T, x.flip(0).T], 0).reshape(-1, 3).permute(1, 0), [(3, 4)]),
    "conv": (
        lambda x, w: F.max_pool2d(F.relu(F.conv2d(x, w, padding=1)), 2),
        [(2, 3, 6, 6), (4, 3, 3, 3)],
    ),
    "where": (lambda x: sp.where(x > 0, x * 2, sp.exp(x)), [(4, 4)]),
    "layer_norm": (lambda x: F.layer_norm(x, (6,)) * 2, [(3, 6)]),
    "multi_output": (lambda x: (x.sum(), x * 2, (x.exp(),)), [(3,)]),
}


@pytest.mark.parametrize("name", list(EAGER_CASES))
@pytest.mark.parametrize("opts", [{}, {"fuse": False, "plan": False}, {"cse": False}])
def test_compiled_matches_eager(name, opts) -> None:
    fn, shapes = EAGER_CASES[name]
    args = [rnd(*s, seed=i) for i, s in enumerate(shapes)]
    c = sp.compile(fn, **opts)
    assert_same(c(*args), fn(*args))
    # A second call with new data reuses the trace and must still match.
    args2 = [rnd(*s, seed=10 + i) for i, s in enumerate(shapes)]
    assert_same(c(*args2), fn(*args2))


def test_retrace_on_new_shape() -> None:
    c = sp.compile(lambda x: x.sum(0))
    assert c(rnd(3, 2)).shape == (2,)
    assert c(rnd(4, 5)).shape == (5,)
    assert len(c._cache) == 2


def test_compiled_value_and_grad_matches_eager() -> None:
    rng = np.random.default_rng(5)
    w1 = sp.tensor(rng.standard_normal((4, 8)) * 0.5, requires_grad=True)
    w2 = sp.tensor(rng.standard_normal((8, 3)) * 0.5, requires_grad=True)

    def step(x, y):
        logits = sp.tanh(x @ w1) @ w2
        loss = F.cross_entropy(logits, y)
        g1, g2 = sp.grad(loss, [w1, w2])
        return loss, g1, g2

    c = sp.compile(step)
    for seed in range(3):
        r = np.random.default_rng(seed)
        x = sp.tensor(r.standard_normal((6, 4)))
        y = sp.tensor(r.integers(0, 3, 6))
        assert_same(c(x, y), step(x, y), rtol=1e-10)


def test_compiled_params_are_read_at_call_time() -> None:
    w = sp.tensor(np.ones(3), requires_grad=True)
    c = sp.compile(lambda x: x * w)
    x = rnd(3)
    np.testing.assert_allclose(c(x).numpy(), x.numpy())
    with sp.no_grad():
        w.mul_(2.0)
    np.testing.assert_allclose(c(x).numpy(), 2 * x.numpy())


def test_compiled_functional_grad() -> None:
    def f(x):
        return (sp.sin(x) * x).sum()

    g = func.grad(f)
    c = sp.compile(g)
    x = rnd(5)
    assert_same(c(x), g(x))


def test_inplace_on_view_is_rejected_while_tracing() -> None:
    def f(x):
        y = x * 1.0
        y[0].mul_(2.0)
        return y

    with pytest.raises(NotImplementedError):
        sp.compile(f)(rnd(3, 2))


def test_inplace_on_plain_tensor_is_traced() -> None:
    def f(x):
        y = x * 1.0
        y.add_(1.0).mul_(3.0)
        return y

    assert_same(sp.compile(f)(rnd(4)), f(rnd(4)))
