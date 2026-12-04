"""Engine behaviour: accumulation, graph lifetime, hooks, in-place hazards."""

from __future__ import annotations

import numpy as np
import pytest

import spindle as sp


def leaf(*shape: int) -> sp.Tensor:
    return sp.tensor(np.random.default_rng(0).standard_normal(shape), requires_grad=True)


def test_grad_accumulates() -> None:
    x = leaf(3)
    (x * 2).sum().backward()
    (x * 3).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [5.0, 5.0, 5.0])


def test_diamond_graph_sums_paths() -> None:
    x = leaf(2)
    y = x * 2
    z = y * y + y
    z.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), 8 * x.detach().numpy() + 2)


def test_backward_twice_needs_retain_graph() -> None:
    x = leaf(3)
    y = (x.exp()).sum()
    y.backward(retain_graph=True)
    y.backward()
    np.testing.assert_allclose(x.grad.numpy(), 2 * np.exp(x.detach().numpy()))
    z = (x.exp()).sum()
    z.backward()
    with pytest.raises(RuntimeError, match="second time"):
        z.backward()


def test_non_scalar_backward_needs_gradient() -> None:
    x = leaf(3)
    with pytest.raises(RuntimeError):
        (x * 2).backward()
    (x * 2).backward(sp.tensor(np.ones(3)))
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 2.0, 2.0])


def test_no_grad_and_enable_grad() -> None:
    x = leaf(2)
    with sp.no_grad():
        y = x * 2
        with sp.enable_grad():
            z = x * 3
    assert not y.requires_grad
    assert z.requires_grad

    @sp.no_grad()
    def f(t):
        return t * 2

    assert not f(x).requires_grad
    sp.set_grad_enabled(False)
    assert not sp.is_grad_enabled()
    sp.set_grad_enabled(True)
    assert sp.is_grad_enabled()


def test_grad_function_does_not_touch_dot_grad() -> None:
    x = leaf(3)
    (g,) = sp.grad((x**2).sum(), x)
    assert x.grad is None
    np.testing.assert_allclose(g.numpy(), 2 * x.detach().numpy())


def test_grad_unused_input() -> None:
    x, y = leaf(2), leaf(2)
    with pytest.raises(RuntimeError, match="not used"):
        sp.grad((x * 2).sum(), [x, y])
    gx, gy = sp.grad((x * 2).sum(), [x, y], allow_unused=True)
    assert gy is None


def test_grad_wrt_non_leaf() -> None:
    x = leaf(3)
    h = x * 2
    out = (h * h).sum()
    (gh,) = sp.grad(out, h)
    np.testing.assert_allclose(gh.numpy(), 2 * h.detach().numpy())


def test_higher_order() -> None:
    x = sp.tensor(1.5, dtype=sp.float64, requires_grad=True)
    y = x**4
    (g1,) = sp.grad(y, x, create_graph=True)
    (g2,) = sp.grad(g1, x, create_graph=True)
    (g3,) = sp.grad(g2, x)
    assert np.isclose(g1.item(), 4 * 1.5**3)
    assert np.isclose(g2.item(), 12 * 1.5**2)
    assert np.isclose(g3.item(), 24 * 1.5)


def test_hooks_modify_gradient() -> None:
    x = leaf(3)
    seen = []
    h = x.register_hook(lambda g: seen.append(g.numpy().copy()) or g * 10)
    (x * 1.0).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [10.0, 10.0, 10.0])
    assert len(seen) == 1
    h.remove()
    x.grad = None
    (x * 1.0).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [1.0, 1.0, 1.0])


def test_hook_on_intermediate() -> None:
    x = leaf(3)
    y = x * 2
    y.register_hook(lambda g: g * 0)
    (y * 3).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.0, 0.0])


def test_retain_grad() -> None:
    x = leaf(3)
    y = x * 2
    y.retain_grad()
    (y * 3).sum().backward()
    np.testing.assert_allclose(y.grad.numpy(), [3.0, 3.0, 3.0])


def test_inplace_on_leaf_requiring_grad_raises() -> None:
    x = leaf(3)
    with pytest.raises(RuntimeError, match="leaf"):
        x.add_(1.0)
    with pytest.raises(RuntimeError, match="leaf"):
        x[0] = 1.0
    with sp.no_grad():
        x.add_(1.0)


def test_inplace_modifying_saved_tensor_is_detected() -> None:
    x = leaf(3)
    y = x.exp()  # saves its output
    z = y * 2
    y.add_(1.0)
    with pytest.raises(RuntimeError, match="in-place"):
        z.sum().backward()


def test_inplace_modifying_saved_input_is_detected() -> None:
    x = leaf(3)
    a = x * 1.0
    b = a.sin()  # saves its input a
    a.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an in-place"):
        b.sum().backward()


def test_inplace_safe_when_not_saved() -> None:
    x = leaf(3)
    a = x * 1.0
    b = a + 1.0  # add saves nothing
    a.mul_(2.0)
    (a.sum() + b.sum()).backward()
    np.testing.assert_allclose(x.grad.numpy(), [3.0, 3.0, 3.0])


def test_inplace_through_view_updates_base_history() -> None:
    x = leaf(2, 3)
    y = x * 1.0
    y[0].mul_(3.0)
    y.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [[3.0, 3.0, 3.0], [1.0, 1.0, 1.0]])


def test_inplace_on_view_of_leaf_raises() -> None:
    x = leaf(2, 3)
    with pytest.raises(RuntimeError, match="view of a leaf"):
        x[0].mul_(2.0)


def test_view_sees_base_inplace_change() -> None:
    x = leaf(4)
    y = x * 1.0
    v = y[1:3]
    y.mul_(5.0)
    v.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [0.0, 5.0, 5.0, 0.0])


def test_fill_cuts_history() -> None:
    x = leaf(3)
    y = x * 2
    y.fill_(1.0)
    assert not y.requires_grad
    z = x * 2
    z[1:].fill_(0.0)
    z.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 0.0, 0.0])


def test_copy_into_non_leaf() -> None:
    x, s = leaf(3), leaf(3)
    y = x * 1.0
    y.copy_(s * 2)
    y.sum().backward()
    assert x.grad is None or np.allclose(x.grad.numpy(), 0)
    np.testing.assert_allclose(s.grad.numpy(), [2.0, 2.0, 2.0])


def test_advanced_index_gradient_scatters_duplicates() -> None:
    x = leaf(4)
    x[[0, 0, 2]].sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [2.0, 0.0, 1.0, 0.0])


def test_bool_mask_gradient() -> None:
    x = leaf(2, 3)
    mask = sp.tensor([[True, False, True], [False, True, False]])
    (x[mask] * 2).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), mask.numpy() * 2.0)


def test_mixed_precision_grads_keep_leaf_dtype() -> None:
    w = sp.tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    x = sp.tensor(np.arange(3.0))  # float64
    y = (w * x).sum()
    assert y.dtype == sp.float64
    y.backward()
    assert w.grad.dtype == sp.float32
    np.testing.assert_allclose(w.grad.numpy(), [0.0, 1.0, 2.0])


def test_detach_shares_storage() -> None:
    x = leaf(3)
    d = x.detach()
    assert not d.requires_grad
    assert np.shares_memory(d.numpy(), x.detach().numpy())


def test_numpy_requires_detach() -> None:
    with pytest.raises(RuntimeError):
        leaf(2).numpy()


def test_backward_inputs_argument() -> None:
    x, y = leaf(2), leaf(2)
    (x * y).sum().backward(inputs=[x])
    assert x.grad is not None
    assert y.grad is None


def test_int_ops_do_not_require_grad() -> None:
    x = leaf(3)
    assert not x.argmax().requires_grad
    assert not (x > 0).requires_grad


def test_requires_grad_cannot_be_unset_on_non_leaf() -> None:
    y = leaf(2) * 2
    with pytest.raises(RuntimeError):
        y.requires_grad_(False)
