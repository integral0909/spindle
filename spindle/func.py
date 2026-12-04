"""Function transforms: grad, vjp, jvp, jacobians, hessian and a simple vmap.

These wrap the tape-based engine and forward-mode dual numbers in a
functional interface. Transforms can be nested, for example
``hessian = jacfwd(jacrev(f))``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle.autograd import forward_ad as fwd
from spindle.autograd.engine import grad as _grad
from spindle.autograd.grad_mode import enable_grad
from spindle.ops.elementwise import alias
from spindle.ops.shape import reshape, stack

__all__ = ["grad", "hessian", "jacfwd", "jacrev", "jvp", "value_and_grad", "vjp", "vmap"]


def _prep(x: Any) -> Any:
    """Make a differentiable stand-in for an input, keeping outer graphs and tangents."""
    if not isinstance(x, Tensor) or not x.dtype.is_floating:
        return x
    if x.requires_grad or x._get_tangent() is not None:
        y = alias(x)
        if not y.requires_grad:
            y.requires_grad_(True)
        return y
    return x.detach().requires_grad_(True)


def _nested(xs: Sequence[Any]) -> bool:
    """True when an outer reverse-mode transform is watching these inputs."""
    return any(isinstance(x, Tensor) and x.requires_grad for x in xs)


def _argnums(argnums: int | Sequence[int]) -> tuple[int, ...]:
    return (argnums,) if isinstance(argnums, int) else tuple(argnums)


def vjp(f: Callable[..., Tensor], *primals: Tensor) -> tuple[Tensor, Callable[[Tensor], Any]]:
    """Return ``f(*primals)`` and a function mapping a cotangent to input cotangents."""
    create = _nested(primals)
    xs = [_prep(p) for p in primals]
    with enable_grad():
        out = f(*xs)

    def vjp_fn(cotangent: Tensor) -> tuple[Tensor, ...]:
        if not out.requires_grad:
            return tuple(Tensor._wrap(np.zeros(x.shape, dtype=x._data.dtype)) for x in xs)
        gs = _grad(out, xs, cotangent, retain_graph=True, create_graph=create, allow_unused=True)
        return tuple(
            g if g is not None else Tensor._wrap(np.zeros(x.shape, dtype=x._data.dtype))
            for g, x in zip(gs, xs)
        )

    return (out if create else out.detach()), vjp_fn


def jvp(
    f: Callable[..., Tensor], primals: Sequence[Tensor], tangents: Sequence[Tensor]
) -> tuple[Tensor, Tensor]:
    """Return ``f(*primals)`` and the Jacobian-vector product with ``tangents``."""
    if len(primals) != len(tangents):
        raise ValueError("primals and tangents must have the same length")
    with fwd.dual_level():
        duals = [fwd.make_dual(p, t) for p, t in zip(primals, tangents)]
        out = f(*duals)
        tan = out._get_tangent()
        if tan is None:
            tan = Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
    return out, tan


def grad(
    f: Callable[..., Tensor], argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Return a function computing the gradient of scalar ``f`` w.r.t. ``argnums``."""
    vg = value_and_grad(f, argnums, has_aux)

    def wrapper(*args: Any) -> Any:
        value, g = vg(*args)
        if has_aux:
            return g, value[1]
        return g

    return wrapper


def value_and_grad(
    f: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Like :func:`grad` but also returns ``f``'s value."""
    nums = _argnums(argnums)

    def wrapper(*args: Any) -> Any:
        create = _nested([args[i] for i in nums])
        xs = list(args)
        for i in nums:
            xs[i] = _prep(args[i])
        with enable_grad():
            res = f(*xs)
        out = res[0] if has_aux else res
        if out.numel() != 1:
            raise ValueError("grad needs a function with a single-element output")
        targets = [xs[i] for i in nums]
        if out.requires_grad:
            gs = _grad(out, targets, create_graph=create, allow_unused=True)
        else:
            gs = tuple(None for _ in targets)
        grads = tuple(
            g if g is not None else Tensor._wrap(np.zeros(t.shape, dtype=t._data.dtype))
            for g, t in zip(gs, targets)
        )
        g_out: Any = grads[0] if isinstance(argnums, int) else grads
        value = out if create else out.detach()
        if not has_aux:
            return value, g_out
        aux = res[1]
        if not create and isinstance(aux, Tensor):
            aux = aux.detach()
        return (value, aux), g_out

    return wrapper


def jacrev(f: Callable[..., Tensor], argnums: int = 0) -> Callable[..., Tensor]:
    """Jacobian by reverse mode: one backward pass per output element."""

    def wrapper(*args: Any) -> Tensor:
        create = _nested([args[argnums]])
        xs = list(args)
        xs[argnums] = _prep(args[argnums])
        x = xs[argnums]
        with enable_grad():
            out = f(*xs)
        rows = []
        flat_n = out.numel()
        for i in range(flat_n):
            onehot = np.zeros(flat_n, dtype=out._data.dtype)
            onehot[i] = 1.0
            ct = Tensor._wrap(onehot.reshape(out.shape))
            if out.requires_grad:
                (g,) = _grad(
                    out, [x], ct, retain_graph=True, create_graph=create, allow_unused=True
                )
            else:
                g = None
            rows.append(g if g is not None else Tensor._wrap(np.zeros(x.shape, x._data.dtype)))
        if not rows:
            return Tensor._wrap(np.zeros(out.shape + x.shape, dtype=x._data.dtype))
        return reshape(stack(rows, 0), out.shape + x.shape)

    return wrapper


def jacfwd(f: Callable[..., Tensor], argnums: int = 0) -> Callable[..., Tensor]:
    """Jacobian by forward mode: one forward pass per input element."""

    def wrapper(*args: Any) -> Tensor:
        x = args[argnums]
        cols = []
        out_shape: tuple[int, ...] = ()
        n = x.numel()
        for j in range(n):
            onehot = np.zeros(n, dtype=x._data.dtype)
            onehot[j] = 1.0

            def g(xj: Tensor) -> Tensor:
                a = list(args)
                a[argnums] = xj
                return f(*a)

            out, tan = jvp(g, (x,), (Tensor._wrap(onehot.reshape(x.shape)),))
            out_shape = out.shape
            cols.append(tan)
        if not cols:
            return Tensor._wrap(np.zeros(x.shape, dtype=x._data.dtype))
        jac = stack(cols, -1)
        return reshape(jac, out_shape + x.shape)

    return wrapper


def hessian(f: Callable[..., Tensor], argnums: int = 0) -> Callable[..., Tensor]:
    """Hessian of a scalar function as forward-over-reverse."""
    return jacfwd(jacrev(f, argnums), argnums)


def vmap(
    f: Callable[..., Any], in_dims: int | None | Sequence[int | None] = 0, out_dims: int = 0
) -> Callable[..., Any]:
    """Map ``f`` over a batch dimension.

    This is a loop over the batch followed by a stack, so it gives the right
    values and gradients but no speed-up.
    """

    def wrapper(*args: Any) -> Any:
        dims = [in_dims] * len(args) if not isinstance(in_dims, Sequence) else list(in_dims)
        if len(dims) != len(args):
            raise ValueError("in_dims must have one entry per argument")
        sizes = {a.shape[d] for a, d in zip(args, dims) if d is not None}
        if len(sizes) != 1:
            raise ValueError(f"mapped dimensions must have one common size, got {sizes}")
        (n,) = sizes
        results = []
        for i in range(n):
            sl = [
                a if d is None else a[(slice(None),) * (d % a.ndim) + (i,)]
                for a, d in zip(args, dims)
            ]
            results.append(f(*sl))
        if isinstance(results[0], tuple):
            return tuple(stack([r[k] for r in results], out_dims) for k in range(len(results[0])))
        return stack(results, out_dims)

    return wrapper
