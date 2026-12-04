"""Optimizer steps against hand-computed values, schedulers and data loading."""

from __future__ import annotations

import math

import numpy as np
import pytest

import spindle as sp
import spindle.nn as nn
from spindle import optim
from spindle.optim import lr_scheduler as S
from spindle.utils.data import DataLoader, TensorDataset, random_split


def quad_steps(opt_cls, n, p0=1.0, **kw):
    """Minimise f(p) = p^2 (gradient 2p) and return p after each step."""
    p = nn.Parameter(sp.tensor([p0], dtype=sp.float64))
    opt = opt_cls([p], **kw)
    out = []
    for _ in range(n):
        opt.zero_grad()
        (p * p).sum().backward()
        opt.step()
        out.append(p.item())
    return out


def test_sgd_plain() -> None:
    # p <- p - 0.1 * 2p = 0.8 p
    np.testing.assert_allclose(quad_steps(optim.SGD, 3, lr=0.1), [0.8, 0.64, 0.512])


def test_sgd_momentum_by_hand() -> None:
    # g=2, buf=2, p=0.8; g=1.6, buf=3.4, p=0.46; g=0.92, buf=3.98, p=0.062
    np.testing.assert_allclose(
        quad_steps(optim.SGD, 3, lr=0.1, momentum=0.9), [0.8, 0.46, 0.062], rtol=1e-12
    )


def test_sgd_nesterov_by_hand() -> None:
    # g=2, buf=2, step=2+0.9*2=3.8, p=0.62
    # g=1.24, buf=0.9*2+1.24=3.04, step=1.24+0.9*3.04=3.976, p=0.2224
    np.testing.assert_allclose(
        quad_steps(optim.SGD, 2, lr=0.1, momentum=0.9, nesterov=True),
        [0.62, 0.2224],
        rtol=1e-12,
    )


def test_sgd_weight_decay_and_dampening() -> None:
    # g = 2p + 0.5p = 2.5 at p=1; p = 1 - 0.1*2.5 = 0.75
    np.testing.assert_allclose(quad_steps(optim.SGD, 1, lr=0.1, weight_decay=0.5), [0.75])
    # dampening only affects later steps: buf2 = 0.9*2 + 0.5*1.6 = 2.6, p = 0.8 - 0.26
    np.testing.assert_allclose(
        quad_steps(optim.SGD, 2, lr=0.1, momentum=0.9, dampening=0.5), [0.8, 0.54], rtol=1e-12
    )
    with pytest.raises(ValueError):
        optim.SGD([nn.Parameter(sp.zeros(1))], lr=0.1, nesterov=True)


def test_adam_by_hand() -> None:
    ps = quad_steps(optim.Adam, 2, lr=0.1)
    # Step 1: m_hat = g, v_hat = g^2, so the step is lr * g/|g| = 0.1.
    assert math.isclose(ps[0], 0.9, rel_tol=1e-7)
    # Step 2 at p=0.9, g=1.8.
    m = 0.9 * 0.2 + 0.1 * 1.8
    v = 0.999 * 0.004 + 0.001 * 1.8**2
    m_hat, v_hat = m / (1 - 0.9**2), v / (1 - 0.999**2)
    assert math.isclose(ps[1], ps[0] - 0.1 * m_hat / (math.sqrt(v_hat) + 1e-8), rel_tol=1e-8)
    assert math.isclose(ps[1], 0.800412, rel_tol=1e-5)


def test_adam_amsgrad_and_l2() -> None:
    ps = quad_steps(optim.Adam, 3, lr=0.1, amsgrad=True)
    assert ps[0] < 1.0 and ps[2] < ps[1] < ps[0]
    # L2 weight decay adds wd*p to the gradient; the first Adam step is still lr.
    assert math.isclose(quad_steps(optim.Adam, 1, lr=0.1, weight_decay=0.3)[0], 0.9, rel_tol=1e-7)


def test_adamw_decoupled_decay() -> None:
    # p = 1*(1 - 0.1*0.1) - 0.1 = 0.89
    assert math.isclose(quad_steps(optim.AdamW, 1, lr=0.1, weight_decay=0.1)[0], 0.89, rel_tol=1e-7)


def test_rmsprop_by_hand() -> None:
    # sq = 0.01*4 = 0.04, avg = 0.2, p = 1 - 0.01*2/0.2 = 0.9
    assert math.isclose(quad_steps(optim.RMSprop, 1, lr=0.01)[0], 0.9, rel_tol=1e-7)
    # centered: ga = 0.02, avg = sqrt(0.04 - 0.0004) = 0.19899..., p = 1 - 0.02/avg
    want = 1 - 0.01 * 2 / (math.sqrt(0.04 - 0.02**2) + 1e-8)
    assert math.isclose(quad_steps(optim.RMSprop, 1, lr=0.01, centered=True)[0], want)
    ps = quad_steps(optim.RMSprop, 2, lr=0.01, momentum=0.5)
    assert math.isclose(ps[0], 0.9, rel_tol=1e-7)


def test_adagrad_by_hand() -> None:
    # sum = 4, p = 1 - 0.1 * 2 / 2 = 0.9 ; sum = 4 + 3.24, p = 0.9 - 0.1*1.8/sqrt(7.24)
    ps = quad_steps(optim.Adagrad, 2, lr=0.1)
    np.testing.assert_allclose(ps, [0.9, 0.9 - 0.18 / math.sqrt(7.24)], rtol=1e-9)


def test_maximize() -> None:
    np.testing.assert_allclose(quad_steps(optim.SGD, 1, lr=0.1, maximize=True), [1.2])


@pytest.mark.parametrize("search", [None, "backtracking"])
def test_lbfgs_quadratic(search) -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 4))
    a = a @ a.T + 4 * np.eye(4)
    b = rng.standard_normal(4)
    x = nn.Parameter(sp.zeros(4, dtype=sp.float64))
    opt = optim.LBFGS(
        [x],
        lr=1.0,
        max_iter=50,
        line_search_fn=search,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )
    A, B = sp.tensor(a), sp.tensor(b)

    def closure():
        opt.zero_grad()
        loss = 0.5 * (x * (A @ x)).sum() - (B * x).sum()
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    np.testing.assert_allclose(x.detach().numpy(), np.linalg.solve(a, b), rtol=1e-5, atol=1e-6)


def test_lbfgs_rosenbrock() -> None:
    xy = nn.Parameter(sp.tensor([-1.5, 2.0], dtype=sp.float64))
    opt = optim.LBFGS([xy], lr=1.0, max_iter=200, line_search_fn="backtracking")

    def closure():
        opt.zero_grad()
        x, y = xy[0], xy[1]
        loss = (1 - x) ** 2 + 100 * (y - x * x) ** 2
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    np.testing.assert_allclose(xy.detach().numpy(), [1.0, 1.0], atol=1e-4)


def test_optimizer_state_dict_roundtrip(tmp_path) -> None:
    sp.manual_seed(0)
    net = nn.Linear(3, 2)
    opt = optim.Adam(net.parameters(), lr=0.01)
    x = sp.randn(4, 3)
    for _ in range(2):
        opt.zero_grad()
        net(x).pow(2).sum().backward()
        opt.step()
    path = str(tmp_path / "opt.spdl")
    sp.save(opt.state_dict(), path)
    net2 = nn.Linear(3, 2)
    net2.load_state_dict(net.state_dict())
    opt2 = optim.Adam(net2.parameters(), lr=0.5)
    opt2.load_state_dict(sp.load(path))
    assert opt2.param_groups[0]["lr"] == 0.01
    for o, n in ((opt, net), (opt2, net2)):
        o.zero_grad()
        n(x).pow(2).sum().backward()
        o.step()
    np.testing.assert_allclose(net.weight.detach().numpy(), net2.weight.detach().numpy())


def test_param_groups() -> None:
    a, b = nn.Parameter(sp.ones(1)), nn.Parameter(sp.ones(1))
    opt = optim.SGD([{"params": [a]}, {"params": [b], "lr": 1.0}], lr=0.1)
    (a + b).sum().backward()
    opt.step()
    assert math.isclose(a.item(), 0.9, rel_tol=1e-6) and b.item() == 0.0
    with pytest.raises(ValueError):
        optim.SGD([a, a], lr=0.1)


def _lrs(sched_fn, n, lr=1.0):
    opt = optim.SGD([nn.Parameter(sp.zeros(1))], lr=lr)
    sch = sched_fn(opt)
    out = [opt.param_groups[0]["lr"]]
    for _ in range(n):
        opt.step()
        sch.step()
        out.append(opt.param_groups[0]["lr"])
    return out


def test_schedulers_closed_form() -> None:
    np.testing.assert_allclose(_lrs(lambda o: S.StepLR(o, 2, 0.5), 5), [1, 1, 0.5, 0.5, 0.25, 0.25])
    np.testing.assert_allclose(
        _lrs(lambda o: S.MultiStepLR(o, [1, 3], 0.1), 4), [1, 0.1, 0.1, 0.01, 0.01]
    )
    np.testing.assert_allclose(_lrs(lambda o: S.ExponentialLR(o, 0.5), 3), [1, 0.5, 0.25, 0.125])
    cos = _lrs(lambda o: S.CosineAnnealingLR(o, 4, eta_min=0.0), 4)
    np.testing.assert_allclose(
        cos, [(1 + math.cos(math.pi * t / 4)) / 2 for t in range(5)], atol=1e-12
    )
    np.testing.assert_allclose(
        _lrs(lambda o: S.LinearLR(o, 0.25, 1.0, 3), 4), [0.25, 0.5, 0.75, 1.0, 1.0]
    )
    np.testing.assert_allclose(
        _lrs(lambda o: S.LambdaLR(o, lambda e: 1 / (e + 1)), 2), [1, 0.5, 1 / 3]
    )


def test_one_cycle_and_sequential() -> None:
    lrs = _lrs(lambda o: S.OneCycleLR(o, max_lr=1.0, total_steps=10), 9)
    assert math.isclose(lrs[0], 1.0 / 25)
    assert max(lrs) == pytest.approx(1.0)
    assert lrs[-1] < lrs[0]

    def seq(o):
        warm = S.LinearLR(o, 0.5, 1.0, 2)
        decay = S.ExponentialLR(o, 0.5)
        return S.SequentialLR(o, [warm, decay], milestones=[2])

    np.testing.assert_allclose(_lrs(seq, 4), [0.5, 0.75, 1.0, 0.5, 0.25])


def test_reduce_on_plateau() -> None:
    opt = optim.SGD([nn.Parameter(sp.zeros(1))], lr=1.0)
    sch = S.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    for loss in [1.0, 0.9, 0.95, 0.95, 0.95, 0.95]:
        sch.step(loss)
    assert sch.get_last_lr() == [0.25]


def test_dataloader_seeded_shuffling() -> None:
    ds = TensorDataset(sp.arange(10), sp.arange(10) * 2)
    a = DataLoader(ds, batch_size=4, shuffle=True, seed=3)
    b = DataLoader(ds, batch_size=4, shuffle=True, seed=3)
    ea = [x.tolist() for x, _ in a]
    eb = [x.tolist() for x, _ in b]
    assert ea == eb
    assert [len(x) for x in ea] == [4, 4, 2]
    assert sorted(sum(ea, [])) == list(range(10))
    second = [x.tolist() for x, _ in a]
    assert second != ea
    for x, y in DataLoader(ds, batch_size=3, shuffle=True, seed=1, drop_last=True):
        assert x.shape == (3,)
        np.testing.assert_array_equal(y.numpy(), 2 * x.numpy())
    assert len(DataLoader(ds, batch_size=3, drop_last=True)) == 3
    assert len(DataLoader(ds, batch_size=3)) == 4
    a.set_epoch(0)
    assert [x.tolist() for x, _ in a] == ea


def test_dataloader_custom_dataset_and_collate() -> None:
    class Squares:
        def __len__(self):
            return 5

        def __getitem__(self, i):
            return {"x": np.array([i, i]), "y": i * i}

    batches = list(DataLoader(Squares(), batch_size=2))
    assert batches[0]["x"].shape == (2, 2)
    assert batches[-1]["y"].tolist() == [16]


def test_random_split() -> None:
    ds = TensorDataset(sp.arange(10))
    a, b = random_split(ds, [7, 3], generator=sp.Generator(0))
    assert len(a) == 7 and len(b) == 3
    seen = sorted([a[i][0].item() for i in range(7)] + [b[i][0].item() for i in range(3)])
    assert seen == list(range(10))
