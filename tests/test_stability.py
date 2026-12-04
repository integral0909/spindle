"""Numerical stability with extreme inputs."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import spindle as sp
import spindle.nn.functional as F


@pytest.fixture(autouse=True)
def _errors_on_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.mark.parametrize("dtype", [sp.float32, sp.float64])
def test_softmax_large_values(dtype) -> None:
    x = sp.tensor([[1e4, 1e4 - 1.0, -1e4], [0.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
    p = sp.softmax(x, -1)
    want = np.array([1 / (1 + math.e**-1), 1 - 1 / (1 + math.e**-1), 0.0])
    np.testing.assert_allclose(p.detach().numpy()[0], want, rtol=1e-6)
    (p[:, 0]).sum().backward()
    assert np.all(np.isfinite(x.grad.numpy()))


@pytest.mark.parametrize("dtype", [sp.float32, sp.float64])
def test_logsumexp_large_and_infinite(dtype) -> None:
    x = sp.tensor([1000.0, 1000.0], dtype=dtype)
    assert math.isclose(sp.logsumexp(x, 0).item(), 1000 + math.log(2), rel_tol=1e-6)
    y = sp.tensor([-math.inf, 0.0], dtype=dtype)
    assert sp.logsumexp(y, 0).item() == 0.0
    z = sp.tensor([-math.inf, -math.inf], dtype=dtype)
    assert sp.logsumexp(z, 0).item() == -math.inf
    w = sp.tensor([-1e4, -1e4 + 1], dtype=dtype, requires_grad=True)
    out = sp.logsumexp(w, 0)
    out.backward()
    # float32 spacing near 1e4 is about 1e-3, which bounds the accuracy here.
    tol = 1e-3 if dtype == sp.float32 else 1e-9
    np.testing.assert_allclose(w.grad.numpy().sum(), 1.0, rtol=tol)


def test_log_softmax_large() -> None:
    x = sp.tensor([[1e5, 0.0, -1e5]], dtype=sp.float64, requires_grad=True)
    lp = sp.log_softmax(x, 1)
    np.testing.assert_allclose(lp.detach().numpy(), [[0.0, -1e5, -2e5]])
    lp[0, 1].backward()
    np.testing.assert_allclose(x.grad.numpy(), [[-1.0, 1.0, 0.0]], atol=1e-12)


def test_sigmoid_and_logsigmoid_extremes() -> None:
    x = sp.tensor([-1000.0, -50.0, 0.0, 50.0, 1000.0], dtype=sp.float64, requires_grad=True)
    s = sp.sigmoid(x)
    np.testing.assert_allclose(s.detach().numpy()[[0, 2, 4]], [0.0, 0.5, 1.0])
    ls = sp.logsigmoid(x)
    assert ls[0].item() == -1000.0
    assert ls[4].item() == 0.0
    (s.sum() + ls.sum()).backward()
    assert np.all(np.isfinite(x.grad.numpy()))


def test_softplus_extremes() -> None:
    x = sp.tensor([-800.0, 800.0], dtype=sp.float64)
    np.testing.assert_allclose(sp.softplus(x).numpy(), [0.0, 800.0])


def test_cross_entropy_huge_logits() -> None:
    logits = sp.tensor([[1e6, -1e6, 0.0], [0.0, 1e6, 0.0]], requires_grad=True)
    loss = F.cross_entropy(logits, sp.tensor([0, 2]))
    assert math.isclose(loss.item(), 0.5e6, rel_tol=1e-6)
    loss.backward()
    assert np.all(np.isfinite(logits.grad.numpy()))


def test_bce_with_logits_extremes() -> None:
    z = sp.tensor([-500.0, 500.0], dtype=sp.float64, requires_grad=True)
    t = sp.tensor([1.0, 0.0], dtype=sp.float64)
    loss = F.binary_cross_entropy_with_logits(z, t, reduction="sum")
    assert math.isclose(loss.item(), 1000.0)
    loss.backward()
    np.testing.assert_allclose(z.grad.numpy(), [-1.0, 1.0])


def test_variance_with_large_offset() -> None:
    a = 1e8 + np.array([1.0, 2.0, 3.0, 4.0])
    assert math.isclose(sp.tensor(a).var().item(), np.var(a, ddof=1), rel_tol=1e-9)


def test_norm_of_tiny_values() -> None:
    x = sp.tensor([3e-200, 4e-200], dtype=sp.float64)
    # sum of squares underflows to zero; documented behaviour, no exception.
    assert sp.norm(x).item() == 0.0
    y = F.normalize(sp.tensor([[0.0, 0.0]]))
    np.testing.assert_array_equal(y.numpy(), [[0.0, 0.0]])


def test_float32_matmul_accuracy() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 64)).astype(np.float32)
    b = rng.standard_normal((64, 64)).astype(np.float32)
    out = (sp.tensor(a) @ sp.tensor(b)).numpy()
    np.testing.assert_allclose(out, a.astype(np.float64) @ b, rtol=1e-4, atol=1e-4)


def test_erf_matches_math_erf() -> None:
    xs = np.concatenate([np.linspace(-7, 7, 4001), [0.0, 1e-12, 2.0, -2.0, 25.0]])
    want = np.array([math.erf(v) for v in xs])
    np.testing.assert_allclose(sp.erf(sp.tensor(xs)).numpy(), want, rtol=1e-14, atol=1e-15)
    assert sp.erf(sp.tensor([0.5], dtype=sp.float32)).dtype == sp.float32
