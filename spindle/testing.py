"""Finite-difference checks for gradients.

These helpers compare the analytic derivatives produced by autograd with
central finite differences. Use float64 inputs; float32 is too coarse.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle._typing import Array
from spindle.autograd import forward_ad as fwd
from spindle.autograd.engine import grad as autograd_grad
from spindle.autograd.grad_mode import enable_grad, no_grad


class GradcheckError(AssertionError):
    """Raised when analytic and numerical derivatives disagree."""


def _outputs(res: Any) -> list[Tensor]:
    if isinstance(res, Tensor):
        res = [res]
    return [r for r in res if isinstance(r, Tensor) and r.dtype.is_floating]


def _dot(outs: Sequence[Tensor], vs: Sequence[Array]) -> float:
    return float(sum(float(np.sum(o._data * v)) for o, v in zip(outs, vs)))


def _compare(name: str, analytic: Array, numeric: Array, atol: float, rtol: float) -> None:
    if analytic.shape != numeric.shape:
        raise GradcheckError(f"{name}: shape {analytic.shape} vs {numeric.shape}")
    if not np.allclose(analytic, numeric, atol=atol, rtol=rtol, equal_nan=False):
        err = np.max(np.abs(analytic - numeric))
        raise GradcheckError(
            f"{name}: max abs error {err:.3e}\nanalytic:\n{analytic}\nnumeric:\n{numeric}"
        )


def _numeric_grads(
    scalar_fn: Callable[[], float], inputs: Sequence[Tensor], eps: float
) -> list[Array]:
    grads = []
    for x in inputs:
        flat = x._data.reshape(-1)
        assert np.shares_memory(flat, x._data) or x._data.size <= 1
        g = np.zeros(x._data.size, dtype=np.float64)
        for j in range(flat.size):
            orig = flat[j]
            flat[j] = orig + eps
            plus = scalar_fn()
            flat[j] = orig - eps
            minus = scalar_fn()
            flat[j] = orig
            g[j] = (plus - minus) / (2 * eps)
        grads.append(g.reshape(x.shape))
    return grads


def gradcheck(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    seed: int = 0,
) -> bool:
    """Check first derivatives of ``fn`` at ``inputs``.

    Every floating tensor in ``inputs`` with ``requires_grad`` is checked. A
    random cotangent ``v`` is drawn and ``v @ J`` from autograd is compared
    with central differences of ``x -> <v, fn(x)>``.
    """
    rng = np.random.default_rng(seed)
    diff = [x for x in inputs if isinstance(x, Tensor) and x.requires_grad]
    with enable_grad():
        outs = _outputs(fn(*inputs))
    if not outs:
        raise GradcheckError("function has no floating outputs")
    vs = [rng.standard_normal(o.shape) for o in outs]
    need = [o for o in outs if o.requires_grad]
    if need:
        idx = [i for i, o in enumerate(outs) if o.requires_grad]
        gos = [Tensor._wrap(vs[i].astype(outs[i]._data.dtype)) for i in idx]
        analytic = autograd_grad(need, diff, gos, allow_unused=True)
    else:
        analytic = tuple(None for _ in diff)

    def scalar() -> float:
        with no_grad():
            return _dot(_outputs(fn(*inputs)), vs)

    numeric = _numeric_grads(scalar, diff, eps)
    for i, (a, n) in enumerate(zip(analytic, numeric)):
        a_arr = np.zeros_like(n) if a is None else np.asarray(a._data, dtype=np.float64)
        _compare(f"input {i}", a_arr, n, atol, rtol)
    return True


def gradgradcheck(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    eps: float = 1e-6,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    seed: int = 1,
) -> bool:
    """Check second derivatives by gradchecking the vector-Jacobian product."""
    rng = np.random.default_rng(seed)
    diff = [x for x in inputs if isinstance(x, Tensor) and x.requires_grad]
    with enable_grad():
        outs = _outputs(fn(*inputs))
    vs = [rng.standard_normal(o.shape) for o in outs]
    ws = [rng.standard_normal(x.shape) for x in diff]

    def h(create: bool) -> Tensor | None:
        with enable_grad():
            res = _outputs(fn(*inputs))
            idx = [i for i, o in enumerate(res) if o.requires_grad]
            if not idx:
                return None
            gos = [Tensor._wrap(vs[i].astype(res[i]._data.dtype)) for i in idx]
            gs = autograd_grad(
                [res[i] for i in idx], diff, gos, create_graph=create, allow_unused=True
            )
            total: Tensor | None = None
            for g, w in zip(gs, ws):
                if g is None:
                    continue
                term = (g * Tensor._wrap(w.astype(g._data.dtype))).sum()
                total = term if total is None else total + term
            return total

    top = h(True)
    if top is None or not top.requires_grad:
        analytic: tuple[Tensor | None, ...] = tuple(None for _ in diff)
    else:
        analytic = autograd_grad([top], diff, allow_unused=True)

    def scalar() -> float:
        v = h(False)
        return 0.0 if v is None else float(v.item())

    numeric = _numeric_grads(scalar, diff, eps)
    for i, (a, n) in enumerate(zip(analytic, numeric)):
        a_arr = np.zeros_like(n) if a is None else np.asarray(a._data, dtype=np.float64)
        _compare(f"second order, input {i}", a_arr, n, atol, rtol)
    return True


def jvpcheck(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    seed: int = 2,
) -> bool:
    """Check forward-mode tangents against a central difference along a random direction."""
    rng = np.random.default_rng(seed)
    diff_idx = [i for i, x in enumerate(inputs) if isinstance(x, Tensor) and x.requires_grad]
    tangents = {i: rng.standard_normal(inputs[i].shape) for i in diff_idx}
    with fwd.dual_level():
        duals = list(inputs)
        for i in diff_idx:
            x = inputs[i]
            duals[i] = fwd.make_dual(x.detach(), Tensor._wrap(tangents[i].astype(x._data.dtype)))
        with no_grad():
            outs = _outputs(fn(*duals))
        analytic = []
        for o in outs:
            t = o._get_tangent()
            analytic.append(np.zeros(o.shape) if t is None else np.asarray(t._data, np.float64))

    def at(sign: float) -> list[Array]:
        for i in diff_idx:
            inputs[i]._data += sign * eps * tangents[i]
        with no_grad():
            res = [np.array(o._data, dtype=np.float64) for o in _outputs(fn(*inputs))]
        for i in diff_idx:
            inputs[i]._data -= sign * eps * tangents[i]
        return res

    plus, minus = at(1.0), at(-1.0)
    for k, (a, p, m) in enumerate(zip(analytic, plus, minus)):
        _compare(f"jvp output {k}", a, (p - m) / (2 * eps), atol, rtol)
    return True
