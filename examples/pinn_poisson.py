"""Physics-informed network for a 1-D Poisson problem.

Solve u''(x) = -pi^2 sin(pi x) on [0, 1] with u(0) = u(1) = 0. The exact
solution is sin(pi x). The loss uses u'' computed by differentiating the
network twice with respect to its input (gradients of gradients), then
the training runs Adam followed by L-BFGS.

    python examples/pinn_poisson.py --adam-steps 1500
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import spindle as sp
import spindle.nn as nn
from spindle import optim


def residual_loss(net: nn.Module, x: sp.Tensor) -> sp.Tensor:
    x = x.detach().requires_grad_(True)
    u = net(x)
    # Each output depends only on its own input row, so the gradient of the
    # sum gives the pointwise derivative.
    (du,) = sp.grad(u.sum(), x, create_graph=True)
    (d2u,) = sp.grad(du.sum(), x, create_graph=True)
    f = -(math.pi**2) * sp.sin(math.pi * x)
    r = d2u - f
    ends = net(sp.tensor([[0.0], [1.0]], dtype=sp.float64))
    return (r * r).mean() + 10.0 * (ends * ends).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam-steps", type=int, default=1500)
    ap.add_argument("--lbfgs-steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sp.manual_seed(args.seed)
    net = nn.Sequential(
        nn.Linear(1, 20), nn.Tanh(), nn.Linear(20, 20), nn.Tanh(), nn.Linear(20, 1)
    ).double()
    x = sp.tensor(np.linspace(0, 1, 64)[:, None])
    opt = optim.Adam(net.parameters(), lr=1e-2)
    sched = optim.lr_scheduler.StepLR(opt, max(1, args.adam_steps // 3), 0.3)
    losses = []
    t0 = time.perf_counter()
    for step in range(1, args.adam_steps + 1):
        loss = residual_loss(net, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % max(1, args.adam_steps // 10) == 0 or step == 1:
            print(f"adam  step {step:5d}  loss {loss.item():.3e}")

    lbfgs = optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=100,
        line_search_fn="backtracking",
        tolerance_change=1e-14,
    )

    def closure() -> sp.Tensor:
        lbfgs.zero_grad()
        loss = residual_loss(net, x)
        loss.backward()
        return loss

    for k in range(1, args.lbfgs_steps + 1):
        lbfgs.step(closure)
        loss = residual_loss(net, x).item()
        losses.append(loss)
        print(f"lbfgs call {k}  loss {loss:.3e}")
    print(f"training took {time.perf_counter() - t0:.1f}s")
    from _plot import sparkline

    print("log10 loss curve:", sparkline([math.log10(v) for v in losses]))
    xt = np.linspace(0, 1, 201)[:, None]
    with sp.no_grad():
        pred = net(sp.tensor(xt)).numpy()[:, 0]
    err = np.abs(pred - np.sin(np.pi * xt[:, 0]))
    print(f"max |u - sin(pi x)| on 201 points: {err.max():.2e}")


if __name__ == "__main__":
    main()
