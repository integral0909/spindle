"""Function transforms, forward mode, custom functions and checkpointing."""

from __future__ import annotations

import numpy as np
import pytest

import spindle as sp
from spindle import func
from spindle.autograd import Function, forward_ad
from spindle.utils import checkpoint


def t64(a) -> sp.Tensor:
    return sp.tensor(np.asarray(a, dtype=np.float64))


def f_poly(x: sp.Tensor) -> sp.Tensor:
    return (x**3).sum() + (x[0] * x[1])


def test_grad_and_value_and_grad() -> None:
    x = t64([1.0, 2.0, 3.0])
    g = func.grad(f_poly)(x)
    np.testing.assert_allclose(g.numpy(), [3 + 2, 12 + 1, 27])
    v, g2 = func.value_and_grad(f_poly)(x)
    assert np.isclose(v.item(), 1 + 8 + 27 + 2)
    np.testing.assert_allclose(g2.numpy(), g.numpy())
    assert not x.requires_grad


def test_grad_argnums_and_aux() -> None:
    def f(a, b):
        return (a * b).sum(), a + b

    a, b = t64([1.0, 2.0]), t64([3.0, 4.0])
    (ga, gb), aux = func.grad(f, argnums=(0, 1), has_aux=True)(a, b)
    np.testing.assert_allclose(ga.numpy(), [3.0, 4.0])
    np.testing.assert_allclose(gb.numpy(), [1.0, 2.0])
    np.testing.assert_allclose(aux.numpy(), [4.0, 6.0])


def test_nested_grad() -> None:
    def f(x):
        return (x**4).sum()

    x = t64([2.0])
    d2 = func.grad(lambda y: func.grad(f)(y).sum())(x)
    np.testing.assert_allclose(d2.numpy(), [12 * 4.0])
    d3 = func.grad(lambda z: func.grad(lambda y: func.grad(f)(y).sum())(z).sum())(x)
    np.testing.assert_allclose(d3.numpy(), [24 * 2.0])


def test_vjp() -> None:
    x = t64([[1.0, 2.0], [3.0, 4.0]])
    out, fn = func.vjp(lambda a: a.exp() * 2, x)
    (g,) = fn(sp.ones_like(out))
    np.testing.assert_allclose(g.numpy(), 2 * np.exp(x.numpy()))


def test_jvp_matches_jacobian() -> None:
    rng = np.random.default_rng(0)
    w = t64(rng.standard_normal((3, 4)))
    x, v = t64(rng.standard_normal(4)), t64(rng.standard_normal(4))

    def f(a):
        return sp.tanh(w @ a)

    out, tan = func.jvp(f, (x,), (v,))
    jac = func.jacrev(f)(x)
    np.testing.assert_allclose(tan.numpy(), jac.numpy() @ v.numpy(), rtol=1e-10)
    np.testing.assert_allclose(func.jacfwd(f)(x).numpy(), jac.numpy(), rtol=1e-10)


def test_hessian_forward_over_reverse() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3, 3))
    a = a + a.T

    def f(x):
        return 0.5 * (x * (t64(a) @ x)).sum() + (x**3).sum()

    x = t64([0.3, -0.2, 0.5])
    h = func.hessian(f)(x)
    np.testing.assert_allclose(h.numpy(), a + np.diag(6 * x.numpy()), rtol=1e-9)


def test_vmap() -> None:
    rng = np.random.default_rng(2)
    xs = t64(rng.standard_normal((5, 3)))
    w = t64(rng.standard_normal((3, 2)))
    out = func.vmap(lambda x, m: x @ m, in_dims=(0, None))(xs, w)
    np.testing.assert_allclose(out.numpy(), xs.numpy() @ w.numpy())
    per_ex = func.vmap(func.grad(lambda x: (x**2).sum()))(xs)
    np.testing.assert_allclose(per_ex.numpy(), 2 * xs.numpy())
    with pytest.raises(ValueError):
        func.vmap(lambda a, b: a + b)(xs, t64(np.zeros((4, 3))))


def test_forward_ad_api() -> None:
    x = t64([1.0, 2.0])
    with forward_ad.dual_level():
        d = forward_ad.make_dual(x, t64([1.0, 0.0]))
        y = (d * d).sum()
        p, t = forward_ad.unpack_dual(y)
        assert np.isclose(t.item(), 2.0)
        assert np.isclose(p.item(), 5.0)
    with pytest.raises(RuntimeError):
        forward_ad.make_dual(x, x)


def test_forward_ad_fallback_through_vjp() -> None:
    # Ops without an explicit jvp rule get one by transposing backward.
    rng = np.random.default_rng(3)
    a = t64(rng.standard_normal((3, 3)) + 3 * np.eye(3))
    b = t64(rng.standard_normal(3))
    v = t64(rng.standard_normal(3))
    _, tan = func.jvp(lambda bb: sp.solve(a, bb), (b,), (v,))
    np.testing.assert_allclose(tan.numpy(), np.linalg.solve(a.numpy(), v.numpy()), rtol=1e-10)


class Cube(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_inputs(0)
        return x**3

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_inputs
        return g * 3 * x * x


class ClipGrad(Function):
    """Identity forward; clips the gradient in backward."""

    @staticmethod
    def forward(ctx, x, limit=1.0):
        ctx.limit = limit
        return x.copy()

    @staticmethod
    def backward(ctx, g):
        return sp.clamp(g, -ctx.limit, ctx.limit)


def test_custom_function() -> None:
    x = t64([1.0, -2.0]).requires_grad_()
    y = Cube.apply(x)
    np.testing.assert_allclose(y.detach().numpy(), [1.0, -8.0])
    (g,) = sp.grad(y.sum(), x, create_graph=True)
    np.testing.assert_allclose(g.detach().numpy(), [3.0, 12.0])
    (gg,) = sp.grad(g.sum(), x)
    np.testing.assert_allclose(gg.numpy(), [6.0, -12.0])
    z = ClipGrad.apply(x, limit=0.5)
    (z * 10).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [0.5, 0.5])


def test_custom_function_jvp_fallback() -> None:
    x = t64([1.0, 2.0])
    _, tan = func.jvp(Cube.apply, (x,), (t64([1.0, 1.0]),))
    np.testing.assert_allclose(tan.numpy(), [3.0, 12.0])


def test_checkpoint_matches_plain() -> None:
    rng = np.random.default_rng(4)
    w = t64(rng.standard_normal((4, 4))).requires_grad_()
    x = t64(rng.standard_normal((2, 4))).requires_grad_()

    def block(h):
        h = sp.tanh(h @ w)
        return sp.nn.functional.dropout(h, 0.3) * 2

    sp.manual_seed(7)
    ref = block(x).sum()
    ref.backward()
    gw, gx = w.grad.numpy().copy(), x.grad.numpy().copy()
    w.grad = None
    x.grad = None
    sp.manual_seed(7)
    out = checkpoint(block, x).sum()
    assert np.isclose(out.item(), ref.item())
    out.backward()
    np.testing.assert_allclose(w.grad.numpy(), gw)
    np.testing.assert_allclose(x.grad.numpy(), gx)


def test_checkpoint_without_grad_mode() -> None:
    x = t64([1.0])
    with sp.no_grad():
        assert checkpoint(lambda a: a * 2, x).item() == 2.0
