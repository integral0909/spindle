"""Eager vs compiled execution, compared with plain numpy where that is meaningful.

Each case is timed as the median of several repeats after a warm-up call.
Times are process CPU time (time.process_time), which is less disturbed by
other programs on the machine than wall-clock time. If numpy's BLAS uses
several threads, their CPU time is added up.

    python benchmarks/bench_compile.py           # full sizes
    python benchmarks/bench_compile.py --quick   # small and fast (used in CI)
"""

from __future__ import annotations

import argparse
import platform
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import spindle as sp
import spindle.nn as nn
import spindle.nn.functional as F


def bench(fn: Callable[[], Any], repeats: int, min_time: float = 0.02) -> float:
    fn()
    n = 1
    while True:
        t0 = time.process_time()
        for _ in range(n):
            fn()
        if time.process_time() - t0 >= min_time or n >= 1 << 14:
            break
        n *= 2
    times = []
    for _ in range(repeats):
        t0 = time.process_time()
        for _ in range(n):
            fn()
        times.append((time.process_time() - t0) / n)
    return statistics.median(times)


def fmt(t: float) -> str:
    if t < 1e-3:
        return f"{t * 1e6:8.1f} us"
    return f"{t * 1e3:8.2f} ms"


def chain_sp(x: sp.Tensor) -> sp.Tensor:
    y = x * 0.7 + 0.1
    y = sp.tanh(y) * x
    z = sp.exp(-(x * x)) * 0.5
    return y + z - x * x * 0.01


def chain_np(x: np.ndarray) -> np.ndarray:
    y = x * 0.7 + 0.1
    y = np.tanh(y) * x
    z = np.exp(-(x * x)) * 0.5
    return y + z - x * x * 0.01


def rows_for_chain(n: int, repeats: int) -> list[tuple[str, float, float, float, float]]:
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n)
    x = sp.tensor(a)
    fused = sp.compile(chain_sp)
    plain = sp.compile(chain_sp, fuse=False, plan=False)
    np.testing.assert_allclose(fused(x).numpy(), chain_np(a), rtol=1e-12)
    with sp.no_grad():
        t_eager = bench(lambda: chain_sp(x), repeats)
    t_np = bench(lambda: chain_np(a), repeats)
    t_fused = bench(lambda: fused(x), repeats)
    t_plain = bench(lambda: plain(x), repeats)
    return [(f"elementwise chain, {n} floats", t_np, t_eager, t_plain, t_fused)]


def mlp_case(batch: int, width: int, repeats: int) -> list[tuple[str, float, float, float, float]]:
    rng = np.random.default_rng(1)
    w1 = rng.standard_normal((784, width)) * 0.05
    w2 = rng.standard_normal((width, width)) * 0.05
    w3 = rng.standard_normal((width, 10)) * 0.05
    xa = rng.standard_normal((batch, 784))
    ya = rng.integers(0, 10, batch)
    W = [sp.tensor(w, requires_grad=True) for w in (w1, w2, w3)]
    x, y = sp.tensor(xa), sp.tensor(ya)

    def fwd(inp: sp.Tensor) -> sp.Tensor:
        h = F.relu(inp @ W[0])
        h = F.relu(h @ W[1])
        return h @ W[2]

    def fwd_np(inp: np.ndarray) -> np.ndarray:
        h = np.maximum(inp @ w1, 0)
        h = np.maximum(h @ w2, 0)
        return h @ w3

    def step(inp: sp.Tensor, tgt: sp.Tensor) -> tuple[sp.Tensor, ...]:
        loss = F.cross_entropy(fwd(inp), tgt)
        return (loss, *sp.grad(loss, W))

    def step_np() -> tuple[Any, ...]:
        h1p = xa @ w1
        h1 = np.maximum(h1p, 0)
        h2p = h1 @ w2
        h2 = np.maximum(h2p, 0)
        z = h2 @ w3
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(batch), ya]).mean()
        dz = p
        dz[np.arange(batch), ya] -= 1
        dz /= batch
        g3 = h2.T @ dz
        dh2 = (dz @ w3.T) * (h2p > 0)
        g2 = h1.T @ dh2
        dh1 = (dh2 @ w2.T) * (h1p > 0)
        g1 = xa.T @ dh1
        return loss, g1, g2, g3

    cf = sp.compile(fwd)
    cs = sp.compile(step)
    np.testing.assert_allclose(cf(x).numpy(), fwd_np(xa), rtol=1e-10)
    ref = step_np()
    got = cs(x, y)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g.numpy(), r, rtol=1e-8, atol=1e-12)
    cf_plain = sp.compile(fwd, fuse=False, plan=False)
    cs_plain = sp.compile(step, fuse=False, plan=False)
    with sp.no_grad():
        t_eager_f = bench(lambda: fwd(x), repeats)
    rows = [
        (
            f"MLP forward, batch {batch}, width {width}",
            bench(lambda: fwd_np(xa), repeats),
            t_eager_f,
            bench(lambda: cf_plain(x), repeats),
            bench(lambda: cf(x), repeats),
        ),
        (
            f"MLP loss + grads, batch {batch}, width {width}",
            bench(step_np, repeats),
            bench(lambda: step(x, y), repeats),
            bench(lambda: cs_plain(x, y), repeats),
            bench(lambda: cs(x, y), repeats),
        ),
    ]
    return rows


def transformer_case(
    batch: int, seq: int, d: int, repeats: int
) -> list[tuple[str, float, float, float, float]]:
    sp.manual_seed(0)
    layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True).double()
    layer.eval()
    x = sp.tensor(np.random.default_rng(2).standard_normal((batch, seq, d)))
    c = sp.compile(lambda a: layer(a, is_causal=True))
    cp = sp.compile(lambda a: layer(a, is_causal=True), fuse=False, plan=False)
    np.testing.assert_allclose(
        c(x).numpy(), layer(x, is_causal=True).detach().numpy(), rtol=1e-10, atol=1e-12
    )
    with sp.no_grad():
        t_eager = bench(lambda: layer(x, is_causal=True), repeats)
    return [
        (
            f"Transformer layer forward, {batch}x{seq}x{d}",
            float("nan"),
            t_eager,
            bench(lambda: cp(x), repeats),
            bench(lambda: c(x), repeats),
        )
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    reps = 3 if args.quick else 7
    rows = []
    rows += rows_for_chain(1_000, reps)
    rows += rows_for_chain(10_000 if args.quick else 1_000_000, reps)
    rows += mlp_case(16 if args.quick else 64, 64 if args.quick else 256, reps)
    rows += transformer_case(
        2 if args.quick else 8, 16 if args.quick else 32, 32 if args.quick else 64, reps
    )
    print(
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"{platform.machine()} {platform.system()}"
    )
    head = f"{'case':44s} {'numpy':>11s} {'eager':>11s} {'compiled':>11s} {'+fusion':>11s}"
    print(head)
    print("-" * len(head))
    for name, t_np, t_e, t_p, t_f in rows:
        np_s = fmt(t_np) if t_np == t_np else "          -"
        print(f"{name:44s} {np_s:>11s} {fmt(t_e):>11s} {fmt(t_p):>11s} {fmt(t_f):>11s}")
    print()
    print("compiled = traced graph with DCE, folding and CSE, no fusion or buffer reuse")
    print("+fusion  = also fuses elementwise chains and reuses buffers (the default)")


if __name__ == "__main__":
    main()
