"""Property tests driven by seeded random generators."""

from __future__ import annotations

import numpy as np
import pytest
from gen import Expr, broadcast_pair, seeds, shape

import spindle as sp
from spindle import func
from spindle.testing import gradcheck, gradgradcheck, jvpcheck


@pytest.mark.parametrize("seed", seeds(40))
def test_broadcast_binary_matches_numpy(seed: int) -> None:
    rng = np.random.default_rng(seed)
    sa, sb = broadcast_pair(rng)
    a, b = rng.standard_normal(sa), rng.standard_normal(sb)
    ta = sp.tensor(a, requires_grad=True)
    tb = sp.tensor(b, requires_grad=True)
    out = ta * tb + ta - tb
    np.testing.assert_allclose(out.detach().numpy(), a * b + a - b)
    out.sum().backward()
    # d/da sum(a*b + a - b) = sum over broadcast of (b + 1)
    full = np.broadcast_shapes(sa, sb)
    ga = np.broadcast_to(b + 1, full)
    gb = np.broadcast_to(a - 1, full)

    def reduce_to(g, s):
        lead = g.ndim - len(s)
        g = g.sum(axis=tuple(range(lead)))
        axes = tuple(i for i, d in enumerate(s) if d == 1 and g.shape[i] != 1)
        return g.sum(axis=axes, keepdims=True).reshape(s)

    np.testing.assert_allclose(ta.grad.numpy(), reduce_to(ga, sa))
    np.testing.assert_allclose(tb.grad.numpy(), reduce_to(gb, sb))


@pytest.mark.parametrize("seed", seeds(30))
def test_random_expressions_forward_and_grads(seed: int) -> None:
    rng = np.random.default_rng(seed)
    expr = Expr(rng, n_inputs=2, depth=4)
    sa, sb = broadcast_pair(rng, max_dims=2)
    a, b = rng.standard_normal(sa), rng.standard_normal(sb)
    want = expr.run([a, b], spindle=False)
    xs = [sp.tensor(a, requires_grad=True), sp.tensor(b, requires_grad=True)]
    got = expr.run(xs, spindle=True)
    np.testing.assert_allclose(np.asarray(got.detach().numpy()), want, rtol=1e-10, atol=1e-12)

    def f(x, y):
        return expr.run([x, y], spindle=True)

    assert gradcheck(f, xs)
    assert jvpcheck(f, xs)
    if seed % 3 == 0:
        assert gradgradcheck(f, xs)


@pytest.mark.parametrize("seed", seeds(20))
def test_jvp_equals_jacobian_vector_product(seed: int) -> None:
    rng = np.random.default_rng(seed)
    expr = Expr(rng, n_inputs=1, depth=3)
    n = int(rng.integers(1, 5))
    x = sp.tensor(rng.standard_normal(n))
    v = sp.tensor(rng.standard_normal(n))

    def f(t):
        return expr.run([t], spindle=True) * sp.ones(n, dtype=sp.float64)

    _, tan = func.jvp(f, (x,), (v,))
    jac = func.jacrev(f)(x)
    np.testing.assert_allclose(tan.numpy(), jac.numpy() @ v.numpy(), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", seeds(20))
def test_gradient_is_linear(seed: int) -> None:
    rng = np.random.default_rng(seed)
    e1, e2 = Expr(rng, 1, 3), Expr(rng, 1, 3)
    x = sp.tensor(rng.standard_normal(shape(rng, 2)))
    alpha, beta = rng.standard_normal(2)

    def f(t):
        return e1.run([t], True).sum()

    def g(t):
        return e2.run([t], True).sum()

    combo = func.grad(lambda t: alpha * f(t) + beta * g(t))(x)
    sep = alpha * func.grad(f)(x) + beta * func.grad(g)(x)
    np.testing.assert_allclose(combo.numpy(), sep.numpy(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", seeds(25))
def test_reshape_permute_roundtrip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    s = shape(rng, 4) or (1,)
    a = rng.standard_normal(s)
    t = sp.tensor(a, requires_grad=True)
    perm = tuple(int(i) for i in rng.permutation(len(s)))
    inv = tuple(int(i) for i in np.argsort(perm))
    back = t.permute(perm).reshape(-1).reshape(tuple(s[p] for p in perm)).permute(inv)
    np.testing.assert_array_equal(back.detach().numpy(), a)
    w = rng.standard_normal(s)
    (back * sp.tensor(w)).sum().backward()
    np.testing.assert_allclose(t.grad.numpy(), w)


@pytest.mark.parametrize("seed", seeds(25))
def test_index_gradient_counts_selections(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    idx = rng.integers(0, n, size=int(rng.integers(1, 10)))
    t = sp.tensor(rng.standard_normal((n, 2)), requires_grad=True)
    t[idx].sum().backward()
    counts = np.zeros(n)
    np.add.at(counts, idx, 1.0)
    np.testing.assert_allclose(t.grad.numpy(), np.repeat(counts[:, None], 2, 1))


@pytest.mark.parametrize("seed", seeds(20))
def test_inplace_matches_out_of_place(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 4))
    ops = rng.integers(0, 5, size=6)
    consts = rng.uniform(0.5, 1.5, size=6)

    def run(inplace: bool):
        x = sp.tensor(a, requires_grad=True)
        y = x * 1.0
        for op, c in zip(ops, consts):
            c = float(c)
            if op == 0:
                y = y.add_(c) if inplace else y + c
            elif op == 1:
                y = y.mul_(c) if inplace else y * c
            elif op == 2:
                y = y.div_(c) if inplace else y / c
            elif op == 3:
                if inplace:
                    y[1:] = y[1:] * c
                else:
                    y = sp.cat([y[:1], y[1:] * c], 0)
            else:
                if inplace:
                    y[:, 0].sub_(c)
                else:
                    y = sp.cat([y[:, :1] - c, y[:, 1:]], 1)
        (y * y).sum().backward()
        return y.detach().numpy().copy(), x.grad.numpy()

    v1, g1 = run(True)
    v2, g2 = run(False)
    np.testing.assert_allclose(v1, v2, rtol=1e-12)
    np.testing.assert_allclose(g1, g2, rtol=1e-12)


@pytest.mark.parametrize("seed", seeds(20))
def test_softmax_properties(seed: int) -> None:
    rng = np.random.default_rng(seed)
    s = shape(rng, 3) or (3,)
    x = sp.tensor(rng.standard_normal(s) * 10)
    for d in range(len(s)):
        p = sp.softmax(x, d).numpy()
        np.testing.assert_allclose(p.sum(d), 1.0, rtol=1e-12)
        lse = sp.logsumexp(x, d).numpy()
        assert np.all(lse >= x.numpy().max(d) - 1e-12)
        np.testing.assert_allclose(sp.log_softmax(x, d).numpy(), np.log(p), atol=1e-10)


@pytest.mark.parametrize("seed", seeds(15))
def test_matmul_matches_einsum(seed: int) -> None:
    rng = np.random.default_rng(seed)
    b = int(rng.integers(1, 3))
    m, k, n = (int(v) for v in rng.integers(1, 5, size=3))
    a = sp.tensor(rng.standard_normal((b, m, k)))
    c = sp.tensor(rng.standard_normal((k, n)))
    np.testing.assert_allclose(
        (a @ c).numpy(), sp.einsum("bmk,kn->bmn", a, c).numpy(), rtol=1e-12, atol=1e-12
    )
