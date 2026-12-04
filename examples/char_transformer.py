"""Character-level Transformer language model on four Shakespeare sonnets.

Trains a small causal Transformer to predict the next character, prints the
loss curve, saves and reloads the weights, and samples some text.

    python examples/char_transformer.py --steps 600
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import time

import numpy as np

import spindle as sp
import spindle.nn as nn
import spindle.nn.functional as F
from spindle import optim
from spindle.optim import lr_scheduler

HERE = os.path.dirname(os.path.abspath(__file__))


class CharTransformer(nn.Module):
    def __init__(self, vocab: int, context: int, d_model: int, heads: int, layers: int) -> None:
        super().__init__()
        self.context = context
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(context, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            4 * d_model,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model, vocab)

    def forward(self, idx: sp.Tensor) -> sp.Tensor:
        t = idx.shape[1]
        h = self.tok(idx) + self.pos(sp.arange(t))
        h = self.blocks(h, is_causal=True)
        return self.head(h)


def batches(data: np.ndarray, context: int, batch: int, rng: np.random.Generator):
    while True:
        starts = rng.integers(0, len(data) - context - 1, batch)
        x = np.stack([data[s : s + context] for s in starts])
        y = np.stack([data[s + 1 : s + context + 1] for s in starts])
        yield sp.tensor(x), sp.tensor(y)


def sample(
    model: CharTransformer,
    start: list[int],
    n: int,
    rng: np.random.Generator,
    temperature: float = 0.8,
) -> list[int]:
    out = list(start)
    model.eval()
    with sp.no_grad():
        for _ in range(n):
            ctx = sp.tensor(np.array([out[-model.context :]]))
            logits = model(ctx)[0, -1].numpy() / temperature
            p = np.exp(logits - logits.max())
            p /= p.sum()
            out.append(int(rng.choice(len(p), p=p)))
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(HERE, "data", "sonnets.txt"), encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    print(f"text: {len(text)} characters, vocabulary: {len(chars)}")

    sp.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = CharTransformer(len(chars), args.context, d_model=48, heads=4, layers=2)
    print(f"parameters: {model.num_parameters()}")
    opt = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    warmup = max(1, args.steps // 10)
    sched = lr_scheduler.SequentialLR(
        opt,
        [
            lr_scheduler.LinearLR(opt, 0.1, 1.0, warmup),
            lr_scheduler.CosineAnnealingLR(opt, max(1, args.steps - warmup), eta_min=1e-4),
        ],
        milestones=[warmup],
    )
    stream = batches(data, args.context, args.batch, rng)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        x, y = next(stream)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(chars)), y.reshape(-1), label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % max(1, args.steps // 10) == 0 or step == 1:
            avg = sum(losses[-20:]) / len(losses[-20:])
            print(f"step {step:4d}  loss {avg:.3f}  lr {sched.get_last_lr()[0]:.2e}")
    elapsed = time.perf_counter() - t0
    print(f"trained {args.steps} steps in {elapsed:.1f}s")
    from _plot import sparkline

    print("loss curve:", sparkline(losses))
    uniform = math.log(len(chars))
    print(f"uniform baseline loss {uniform:.3f}, final loss {sum(losses[-20:]) / 20:.3f}")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "char_transformer.spdl")
        sp.save(model.state_dict(), path, metadata={"chars": "".join(chars)})
        restored = CharTransformer(len(chars), args.context, d_model=48, heads=4, layers=2)
        restored.load_state_dict(sp.load(path))
    seed_text = "Shall I "
    ids = sample(restored, [stoi[c] for c in seed_text], 160, rng)
    print("sample:")
    print("".join(chars[i] for i in ids))


if __name__ == "__main__":
    main()
