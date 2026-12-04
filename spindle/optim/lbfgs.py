"""Limited-memory BFGS."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from spindle._typing import Array
from spindle.autograd.grad_mode import enable_grad
from spindle.optim.optimizer import Optimizer


class LBFGS(Optimizer):
    """L-BFGS with an optional backtracking (Armijo) line search.

    ``step(closure)`` needs a closure that zeroes the gradients, computes the
    loss, calls ``backward`` and returns the loss. One call runs up to
    ``max_iter`` iterations. All parameters must be in one group.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1.0,
        max_iter: int = 20,
        max_eval: int | None = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100,
        line_search_fn: str | None = None,
    ) -> None:
        if line_search_fn not in (None, "backtracking"):
            raise ValueError("line_search_fn must be None or 'backtracking'")
        super().__init__(
            params,
            dict(
                lr=lr,
                max_iter=max_iter,
                max_eval=max_eval or max_iter * 5 // 4,
                tolerance_grad=tolerance_grad,
                tolerance_change=tolerance_change,
                history_size=history_size,
                line_search_fn=line_search_fn,
            ),
        )
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS supports a single parameter group")
        self._params = self.param_groups[0]["params"]
        self._lstate: dict[str, Any] = {"func_evals": 0, "n_iter": 0}

    def _flat_grad(self) -> Array:
        parts = []
        for p in self._params:
            if p.grad is None:
                parts.append(np.zeros(p.numel()))
            else:
                parts.append(np.asarray(p.grad._data, dtype=np.float64).reshape(-1))
        return np.concatenate(parts)

    def _flat_params(self) -> Array:
        return np.concatenate([np.asarray(p._data, np.float64).reshape(-1) for p in self._params])

    def _set_params(self, flat: Array) -> None:
        i = 0
        for p in self._params:
            n = p.numel()
            self._update(p, flat[i : i + n].reshape(p.shape))
            i += n

    def _evaluate(self, closure: Callable[[], Any]) -> tuple[float, Array]:
        with enable_grad():
            loss = float(closure())
        self._lstate["func_evals"] += 1
        return loss, self._flat_grad()

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        if closure is None:
            raise ValueError("LBFGS needs a closure")
        g = self.param_groups[0]
        lr, max_iter, max_eval = g["lr"], g["max_iter"], g["max_eval"]
        tol_g, tol_c, hist = g["tolerance_grad"], g["tolerance_change"], g["history_size"]
        st = self._lstate
        loss, flat_g = self._evaluate(closure)
        orig_loss = loss
        evals = 1
        if np.max(np.abs(flat_g)) <= tol_g:
            return orig_loss
        old_s: list[Array] = st.setdefault("old_s", [])
        old_y: list[Array] = st.setdefault("old_y", [])
        d: Array | None = st.get("d")
        t: float = st.get("t", lr)
        prev_g: Array | None = st.get("prev_flat_grad")
        h_diag: float = st.get("H_diag", 1.0)
        n_iter = 0
        while n_iter < max_iter:
            n_iter += 1
            st["n_iter"] += 1
            if st["n_iter"] == 1 or d is None or prev_g is None:
                d = -flat_g
                old_s.clear()
                old_y.clear()
                h_diag = 1.0
            else:
                y = flat_g - prev_g
                s = d * t
                ys = float(y @ s)
                if ys > 1e-10:
                    if len(old_s) == hist:
                        old_s.pop(0)
                        old_y.pop(0)
                    old_s.append(s)
                    old_y.append(y)
                    h_diag = ys / float(y @ y)
                # Two-loop recursion.
                q = -flat_g
                alphas = []
                for si, yi in zip(reversed(old_s), reversed(old_y)):
                    rho = 1.0 / float(yi @ si)
                    a = rho * float(si @ q)
                    alphas.append(a)
                    q = q - a * yi
                r = q * h_diag
                for (si, yi), a in zip(zip(old_s, old_y), reversed(alphas)):
                    rho = 1.0 / float(yi @ si)
                    b = rho * float(yi @ r)
                    r = r + si * (a - b)
                d = r
            prev_g = flat_g.copy()
            prev_loss = loss
            if st["n_iter"] == 1:
                t = min(1.0, 1.0 / float(np.sum(np.abs(flat_g)))) * lr
            else:
                t = lr
            gtd = float(flat_g @ d)
            if gtd > -tol_c:
                break
            x0 = self._flat_params()
            if g["line_search_fn"] == "backtracking":
                while True:
                    self._set_params(x0 + t * d)
                    loss, flat_g = self._evaluate(closure)
                    evals += 1
                    if loss <= prev_loss + 1e-4 * t * gtd or t < 1e-10 or evals >= max_eval:
                        break
                    t *= 0.5
            else:
                self._set_params(x0 + t * d)
                if n_iter != max_iter:
                    loss, flat_g = self._evaluate(closure)
                    evals += 1
            if n_iter == max_iter or evals >= max_eval:
                break
            if np.max(np.abs(flat_g)) <= tol_g:
                break
            if np.max(np.abs(d * t)) <= tol_c or abs(loss - prev_loss) < tol_c:
                break
        st["d"], st["t"], st["prev_flat_grad"], st["H_diag"] = d, t, prev_g, h_diag
        return orig_loss
