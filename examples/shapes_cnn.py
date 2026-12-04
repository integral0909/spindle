"""A small CNN that tells circles, squares and triangles apart.

The images are generated on the fly (16x16, random size, position and
noise), so nothing is downloaded.

    python examples/shapes_cnn.py --epochs 8
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import spindle as sp
import spindle.nn as nn
import spindle.nn.functional as F
from spindle import optim
from spindle.utils.data import DataLoader, TensorDataset

CLASSES = ("circle", "square", "triangle")


def make_shapes(n: int, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    images = np.zeros((n, 1, size, size), dtype=np.float32)
    labels = rng.integers(0, 3, n)
    for i, lab in enumerate(labels):
        r = rng.uniform(3.0, 6.0)
        cx, cy = rng.uniform(r, size - r, 2)
        if lab == 0:
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        elif lab == 1:
            mask = (np.abs(xx - cx) <= r * 0.8) & (np.abs(yy - cy) <= r * 0.8)
        else:
            top = cy - r
            mask = (yy >= top) & (yy <= cy + r) & (np.abs(xx - cx) <= (yy - top) * 0.6)
        images[i, 0] = mask.astype(np.float32)
    images += rng.normal(0, 0.2, images.shape).astype(np.float32)
    return images, labels


class ShapeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(16 * 4 * 4, 3))

    def forward(self, x: sp.Tensor) -> sp.Tensor:
        return self.classifier(self.features(x))


def accuracy(model: nn.Module, x: sp.Tensor, y: sp.Tensor) -> float:
    model.eval()
    with sp.no_grad():
        pred = model(x).argmax(1)
    model.train()
    return float((pred == y).numpy().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--train", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    xtr, ytr = make_shapes(args.train, 16, rng)
    xte, yte = make_shapes(300, 16, rng)
    sp.manual_seed(args.seed)
    model = ShapeNet()
    opt = optim.Adam(model.parameters(), lr=3e-3)
    loader = DataLoader(
        TensorDataset(sp.tensor(xtr), sp.tensor(ytr)), batch_size=32, shuffle=True, seed=args.seed
    )
    xte_t, yte_t = sp.tensor(xte), sp.tensor(yte)
    print(f"train {len(xtr)} images, test {len(xte)}, parameters {model.num_parameters()}")
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        total, count = 0.0, 0
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            count += len(yb)
        acc = accuracy(model, xte_t, yte_t)
        print(f"epoch {epoch}  train loss {total / count:.4f}  test accuracy {acc:.3f}")
    print(f"done in {time.perf_counter() - t0:.1f}s")
    model.eval()
    with sp.no_grad():
        pred = model(xte_t).argmax(1).numpy()
    for k, name in enumerate(CLASSES):
        sel = yte == k
        print(f"  {name:8s} accuracy {(pred[sel] == k).mean():.3f} ({sel.sum()} images)")


if __name__ == "__main__":
    main()
