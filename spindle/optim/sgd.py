"""First-order optimizers: SGD, Adam, AdamW, RMSprop, Adagrad."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from spindle.autograd.grad_mode import enable_grad
from spindle.optim.optimizer import Optimizer


def _closure(closure: Callable[[], Any] | None) -> Any:
    if closure is None:
        return None
    with enable_grad():
        return closure()


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and Nesterov momentum.

    With momentum ``mu`` and dampening ``d``::

        buf = g                      (first step)
        buf = mu * buf + (1 - d) * g (later steps)
        update = g + mu * buf if nesterov else buf
        p = p - lr * update
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        maximize: bool = False,
    ) -> None:
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum needs momentum > 0 and dampening = 0")
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                dampening=dampening,
                weight_decay=weight_decay,
                nesterov=nesterov,
                maximize=maximize,
            ),
        )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = _closure(closure)
        for g in self.param_groups:
            for p in g["params"]:
                grad = self._grad(p, g["maximize"])
                if grad is None:
                    continue
                d = grad
                if g["weight_decay"]:
                    d = d + g["weight_decay"] * p._data
                mu = g["momentum"]
                if mu:
                    st = self._state(p)
                    buf = st.get("momentum_buffer")
                    if buf is None:
                        buf = np.array(d, dtype=p._data.dtype, copy=True)
                    else:
                        buf = mu * buf + (1 - g["dampening"]) * d
                    st["momentum_buffer"] = buf
                    d = d + mu * buf if g["nesterov"] else buf
                self._update(p, p._data - g["lr"] * d)
        return loss


class Adam(Optimizer):
    """Adam with bias correction and optional AMSGrad.

    ``weight_decay`` here is L2 regularisation added to the gradient; use
    :class:`AdamW` for decoupled weight decay.
    """

    decoupled = False

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        maximize: bool = False,
    ) -> None:
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("betas must be in [0, 1)")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                amsgrad=amsgrad,
                maximize=maximize,
            ),
        )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = _closure(closure)
        for g in self.param_groups:
            b1, b2 = g["betas"]
            lr, wd, eps = g["lr"], g["weight_decay"], g["eps"]
            for p in g["params"]:
                grad = self._grad(p, g["maximize"])
                if grad is None:
                    continue
                st = self._state(p)
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = np.zeros_like(p._data)
                    st["exp_avg_sq"] = np.zeros_like(p._data)
                    if g["amsgrad"]:
                        st["max_exp_avg_sq"] = np.zeros_like(p._data)
                st["step"] += 1
                t = st["step"]
                data = p._data
                if wd and self.decoupled:
                    data = data * (1 - lr * wd)
                elif wd:
                    grad = grad + wd * p._data
                m = st["exp_avg"] = b1 * st["exp_avg"] + (1 - b1) * grad
                v = st["exp_avg_sq"] = b2 * st["exp_avg_sq"] + (1 - b2) * grad * grad
                if g["amsgrad"]:
                    v = st["max_exp_avg_sq"] = np.maximum(st["max_exp_avg_sq"], v)
                m_hat = m / (1 - b1**t)
                v_hat = v / (1 - b2**t)
                self._update(p, data - lr * m_hat / (np.sqrt(v_hat) + eps))
        return loss


class AdamW(Adam):
    """Adam with decoupled weight decay: ``p *= 1 - lr * weight_decay`` each step."""

    decoupled = True

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        maximize: bool = False,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize)


class RMSprop(Optimizer):
    """RMSprop with optional momentum and centering."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        super().__init__(
            params,
            dict(
                lr=lr,
                alpha=alpha,
                eps=eps,
                weight_decay=weight_decay,
                momentum=momentum,
                centered=centered,
            ),
        )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = _closure(closure)
        for g in self.param_groups:
            a, eps, lr = g["alpha"], g["eps"], g["lr"]
            for p in g["params"]:
                grad = self._grad(p)
                if grad is None:
                    continue
                if g["weight_decay"]:
                    grad = grad + g["weight_decay"] * p._data
                st = self._state(p)
                if not st:
                    st["square_avg"] = np.zeros_like(p._data)
                    if g["momentum"]:
                        st["momentum_buffer"] = np.zeros_like(p._data)
                    if g["centered"]:
                        st["grad_avg"] = np.zeros_like(p._data)
                sq = st["square_avg"] = a * st["square_avg"] + (1 - a) * grad * grad
                if g["centered"]:
                    ga = st["grad_avg"] = a * st["grad_avg"] + (1 - a) * grad
                    avg = np.sqrt(sq - ga * ga) + eps
                else:
                    avg = np.sqrt(sq) + eps
                if g["momentum"]:
                    buf = st["momentum_buffer"] = g["momentum"] * st["momentum_buffer"] + grad / avg
                    self._update(p, p._data - lr * buf)
                else:
                    self._update(p, p._data - lr * grad / avg)
        return loss


class Adagrad(Optimizer):
    """Adagrad: per-element step sizes from the running sum of squared gradients."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        eps: float = 1e-10,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
    ) -> None:
        super().__init__(
            params,
            dict(
                lr=lr,
                eps=eps,
                weight_decay=weight_decay,
                initial_accumulator_value=initial_accumulator_value,
            ),
        )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = _closure(closure)
        for g in self.param_groups:
            for p in g["params"]:
                grad = self._grad(p)
                if grad is None:
                    continue
                if g["weight_decay"]:
                    grad = grad + g["weight_decay"] * p._data
                st = self._state(p)
                if not st:
                    st["sum"] = np.full_like(p._data, g["initial_accumulator_value"])
                st["sum"] = st["sum"] + grad * grad
                self._update(p, p._data - g["lr"] * grad / (np.sqrt(st["sum"]) + g["eps"]))
        return loss
