"""Modules, layers and losses against numpy reference implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest

import spindle as sp
import spindle.nn as nn
import spindle.nn.functional as F
from spindle.testing import gradcheck


def np_sigmoid(x):
    return 1 / (1 + np.exp(-x))


def test_module_registration_and_state_dict() -> None:
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(3, 4)
            self.bn = nn.BatchNorm1d(4)
            self.fc2 = nn.Linear(4, 2, bias=False)
            self.scale = nn.Parameter(sp.ones(1))
            self.register_buffer("steps", sp.zeros(1), persistent=False)

        def forward(self, x):
            return self.fc2(F.relu(self.bn(self.fc1(x)))) * self.scale

    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert names == ["scale", "fc1.weight", "fc1.bias", "bn.weight", "bn.bias", "fc2.weight"]
    sd = net.state_dict()
    assert "bn.running_mean" in sd and "bn.num_batches_tracked" in sd
    assert "steps" not in sd
    assert net.num_parameters() == 1 + 12 + 4 + 4 + 4 + 8
    other = Net()
    other.load_state_dict(sd)
    for (n1, p1), (n2, p2) in zip(net.state_dict().items(), other.state_dict().items()):
        assert n1 == n2
        np.testing.assert_array_equal(p1.numpy(), p2.numpy())
    with pytest.raises(KeyError):
        other.load_state_dict({"fc1.weight": sd["fc1.weight"]})
    missing, unexpected = other.load_state_dict({"fc1.weight": sd["fc1.weight"], "x": 1}, False)
    assert "fc2.weight" in missing and unexpected == ["x"]
    with pytest.raises(ValueError, match="shape"):
        other.load_state_dict({**sd, "fc1.weight": sp.zeros(2, 2)})


def test_train_eval_and_zero_grad() -> None:
    net = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
    net.eval()
    assert not net[1].training
    x = sp.ones(4, 2)
    np.testing.assert_array_equal(net(x).detach().numpy(), net(x).detach().numpy())
    net.train()
    assert net[1].training
    net(x).sum().backward()
    assert net[0].weight.grad is not None
    net.zero_grad()
    assert net[0].weight.grad is None


def test_forward_hooks() -> None:
    lin = nn.Linear(2, 2)
    seen = []
    h1 = lin.register_forward_pre_hook(lambda m, args: (args[0] * 0,))
    h2 = lin.register_forward_hook(lambda m, args, out: seen.append(out.shape) or out * 2)
    out = lin(sp.ones(1, 2))
    np.testing.assert_allclose(out.detach().numpy(), 2 * lin.bias.detach().numpy()[None])
    assert seen == [(1, 2)]
    h1.remove()
    h2.remove()
    np.testing.assert_allclose(
        lin(sp.ones(1, 2)).detach().numpy(),
        (np.ones((1, 2)) @ lin.weight.detach().numpy().T + lin.bias.detach().numpy()),
        rtol=1e-6,
    )


def test_containers() -> None:
    ml = nn.ModuleList([nn.Linear(1, 1) for _ in range(3)])
    assert len(ml) == 3 and len(list(ml.parameters())) == 6
    md = nn.ModuleDict({"a": nn.Linear(1, 1)})
    md["b"] = nn.Linear(1, 2)
    assert sorted(md.keys()) == ["a", "b"] and "b" in md
    seq = nn.Sequential(nn.Linear(2, 3), nn.ReLU()).append(nn.Linear(3, 1))
    assert seq(sp.ones(5, 2)).shape == (5, 1)
    assert "Linear(in_features=2" in repr(seq)


def test_shared_parameters_counted_once() -> None:
    lin = nn.Linear(2, 2)
    seq = nn.Sequential(lin, lin)
    assert len(list(seq.parameters())) == 2


def test_module_dtype_conversion() -> None:
    net = nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3))
    net.double()
    assert all(p.dtype == sp.float64 for p in net.parameters())
    out = net(sp.ones(2, 3, dtype=sp.float64))
    assert out.dtype == sp.float64
    net.float()
    x64 = sp.ones(2, 3, dtype=sp.float64)
    out = net(x64)  # float32 weights, float64 input: promotes to float64
    assert out.dtype == sp.float64
    out.sum().backward()
    assert net[0].weight.grad.dtype == sp.float32


def test_linear_matches_numpy() -> None:
    lin = nn.Linear(4, 3)
    x = np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32)
    want = x @ lin.weight.detach().numpy().T + lin.bias.detach().numpy()
    np.testing.assert_allclose(lin(sp.tensor(x)).detach().numpy(), want, rtol=1e-5)
    bound = 1 / math.sqrt(4)
    assert np.all(np.abs(lin.weight.detach().numpy()) <= bound + 1e-7)


def naive_conv2d(x, w, b, stride, pad, dil, groups):
    n, c, h, wd = x.shape
    co, cg, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    oh = (h + 2 * pad - dil * (kh - 1) - 1) // stride + 1
    ow = (wd + 2 * pad - dil * (kw - 1) - 1) // stride + 1
    out = np.zeros((n, co, oh, ow))
    per = co // groups
    for o in range(co):
        g = o // per
        for i in range(oh):
            for j in range(ow):
                patch = xp[
                    :,
                    g * cg : (g + 1) * cg,
                    i * stride : i * stride + dil * (kh - 1) + 1 : dil,
                    j * stride : j * stride + dil * (kw - 1) + 1 : dil,
                ]
                out[:, o, i, j] = (patch * w[o]).sum(axis=(1, 2, 3))
        if b is not None:
            out[:, o] += b[o]
    return out


@pytest.mark.parametrize(
    ("stride", "pad", "dil", "groups"), [(1, 0, 1, 1), (2, 1, 1, 1), (1, 2, 2, 2), (2, 1, 2, 4)]
)
def test_conv2d_matches_naive(stride, pad, dil, groups) -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 4, 7, 6))
    w = rng.standard_normal((8, 4 // groups, 3, 3))
    b = rng.standard_normal(8)
    got = F.conv2d(sp.tensor(x), sp.tensor(w), sp.tensor(b), stride, pad, dil, groups)
    np.testing.assert_allclose(
        got.numpy(), naive_conv2d(x, w, b, stride, pad, dil, groups), rtol=1e-10, atol=1e-10
    )


def test_conv1d_and_pooling_values() -> None:
    x = sp.tensor(np.arange(8.0).reshape(1, 1, 8))
    w = sp.tensor(np.array([[[1.0, -1.0]]]))
    np.testing.assert_allclose(F.conv1d(x, w).numpy(), -np.ones((1, 1, 7)))
    np.testing.assert_allclose(F.max_pool1d(x, 2).numpy(), [[[1, 3, 5, 7]]])
    img = sp.tensor(np.arange(16.0).reshape(1, 1, 4, 4))
    np.testing.assert_allclose(F.max_pool2d(img, 2).numpy(), [[[[5, 7], [13, 15]]]])
    np.testing.assert_allclose(F.avg_pool2d(img, 2).numpy(), [[[[2.5, 4.5], [10.5, 12.5]]]])
    np.testing.assert_allclose(F.adaptive_avg_pool2d(img, 1).numpy(), [[[[7.5]]]])
    padded = F.max_pool2d(sp.tensor(-np.ones((1, 1, 2, 2))), 2, 1, 1)
    np.testing.assert_allclose(padded.numpy(), -np.ones((1, 1, 3, 3)))


def np_lstm(x, h, c, wih, whh, bih, bhh):
    outs = []
    hs = h.shape[-1]
    for t in range(x.shape[0]):
        g = x[t] @ wih.T + bih + h @ whh.T + bhh
        i, f, gg, o = (g[:, k * hs : (k + 1) * hs] for k in range(4))
        c = np_sigmoid(f) * c + np_sigmoid(i) * np.tanh(gg)
        h = np_sigmoid(o) * np.tanh(c)
        outs.append(h)
    return np.stack(outs), h, c


def np_gru(x, h, wih, whh, bih, bhh):
    outs = []
    hs = h.shape[-1]
    for t in range(x.shape[0]):
        gi = x[t] @ wih.T + bih
        gh = h @ whh.T + bhh
        r = np_sigmoid(gi[:, :hs] + gh[:, :hs])
        z = np_sigmoid(gi[:, hs : 2 * hs] + gh[:, hs : 2 * hs])
        n = np.tanh(gi[:, 2 * hs :] + r * gh[:, 2 * hs :])
        h = (1 - z) * n + z * h
        outs.append(h)
    return np.stack(outs), h


def _p(m, name):
    return getattr(m, name).detach().numpy().astype(np.float64)


def test_lstm_matches_numpy() -> None:
    sp.manual_seed(0)
    lstm = nn.LSTM(3, 5, num_layers=2).double()
    x = np.random.default_rng(2).standard_normal((6, 2, 3))
    out, (hn, cn) = lstm(sp.tensor(x))
    h0 = np.zeros((2, 5))
    o1, h1, c1 = np_lstm(
        x, h0, h0, *(_p(lstm, f"{k}_l0") for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
    )
    o2, h2, c2 = np_lstm(
        o1, h0, h0, *(_p(lstm, f"{k}_l1") for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
    )
    np.testing.assert_allclose(out.detach().numpy(), o2, rtol=1e-10)
    np.testing.assert_allclose(hn.detach().numpy(), np.stack([h1, h2]), rtol=1e-10)
    np.testing.assert_allclose(cn.detach().numpy(), np.stack([c1, c2]), rtol=1e-10)


def test_gru_bidirectional_matches_numpy() -> None:
    sp.manual_seed(1)
    gru = nn.GRU(3, 4, batch_first=True, bidirectional=True).double()
    x = np.random.default_rng(3).standard_normal((2, 5, 3))
    out, hn = gru(sp.tensor(x))
    xs = x.transpose(1, 0, 2)
    h0 = np.zeros((2, 4))
    names = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
    of, hf = np_gru(xs, h0, *(_p(gru, f"{k}_l0") for k in names))
    ob, hb = np_gru(xs[::-1], h0, *(_p(gru, f"{k}_l0_reverse") for k in names))
    want = np.concatenate([of, ob[::-1]], -1).transpose(1, 0, 2)
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=1e-10)
    np.testing.assert_allclose(hn.detach().numpy(), np.stack([hf, hb]), rtol=1e-10)


def test_rnn_cells_and_gradcheck() -> None:
    sp.manual_seed(2)
    cell = nn.LSTMCell(2, 3).double()
    x = sp.tensor(np.random.default_rng(4).standard_normal((2, 2)), requires_grad=True)
    assert gradcheck(lambda a: cell(a)[0], [x])
    gcell = nn.GRUCell(2, 3).double()
    assert gradcheck(lambda a: gcell(a), [x])
    lstm = nn.LSTM(2, 3).double()
    seq = sp.tensor(np.random.default_rng(5).standard_normal((4, 1, 2)), requires_grad=True)
    assert gradcheck(lambda a: lstm(a)[0], [seq])


def np_mha(q, k, v, mha, mask=None):
    e = q.shape[-1]
    h = mha.num_heads
    d = e // h
    w = _p(mha, "in_proj_weight")
    b = _p(mha, "in_proj_bias")
    qq = q @ w[:e].T + b[:e]
    kk = k @ w[e : 2 * e].T + b[e : 2 * e]
    vv = v @ w[2 * e :].T + b[2 * e :]
    n, lq, lk = q.shape[0], q.shape[1], k.shape[1]
    qq = qq.reshape(n, lq, h, d).transpose(0, 2, 1, 3)
    kk = kk.reshape(n, lk, h, d).transpose(0, 2, 1, 3)
    vv = vv.reshape(n, lk, h, d).transpose(0, 2, 1, 3)
    s = qq @ kk.transpose(0, 1, 3, 2) / math.sqrt(d)
    if mask is not None:
        s = np.where(mask, -np.inf, s)
    s = s - s.max(-1, keepdims=True)
    a = np.exp(s) / np.exp(s).sum(-1, keepdims=True)
    o = (a @ vv).transpose(0, 2, 1, 3).reshape(n, lq, e)
    wo = mha.out_proj.weight.detach().numpy()
    bo = mha.out_proj.bias.detach().numpy()
    return o @ wo.T + bo, a.mean(1)


def test_multihead_attention_matches_numpy() -> None:
    sp.manual_seed(3)
    mha = nn.MultiheadAttention(8, 2, batch_first=True).double()
    rng = np.random.default_rng(6)
    q = rng.standard_normal((2, 3, 8))
    kv = rng.standard_normal((2, 5, 8))
    out, w = mha(sp.tensor(q), sp.tensor(kv), sp.tensor(kv))
    want, want_w = np_mha(q, kv, kv, mha)
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=1e-10)
    np.testing.assert_allclose(w.detach().numpy(), want_w, rtol=1e-10)
    pad = np.zeros((2, 5), dtype=bool)
    pad[0, 3:] = True
    out, _ = mha(sp.tensor(q), sp.tensor(kv), sp.tensor(kv), key_padding_mask=sp.tensor(pad))
    want, _ = np_mha(q, kv, kv, mha, mask=pad[:, None, None, :])
    np.testing.assert_allclose(out.detach().numpy(), want, rtol=1e-10)


def test_causal_attention_ignores_future() -> None:
    sp.manual_seed(4)
    mha = nn.MultiheadAttention(4, 1, batch_first=True).double()
    x = sp.tensor(np.random.default_rng(7).standard_normal((1, 4, 4)))
    out1, _ = mha(x, x, x, is_causal=True)
    x2 = x.clone()
    x2.data[0, 3] += 10.0
    out2, _ = mha(x2, x2, x2, is_causal=True)
    np.testing.assert_allclose(out1.detach().numpy()[0, :3], out2.detach().numpy()[0, :3])


@pytest.mark.parametrize("norm_first", [False, True])
def test_transformer_encoder_layer_gradcheck(norm_first) -> None:
    sp.manual_seed(5)
    layer = nn.TransformerEncoderLayer(
        4, 2, 8, dropout=0.0, batch_first=True, norm_first=norm_first, activation="gelu"
    ).double()
    x = sp.tensor(np.random.default_rng(8).standard_normal((1, 3, 4)), requires_grad=True)
    assert gradcheck(lambda a: layer(a, is_causal=True), [x])
    enc = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(4).double())
    assert enc(x).shape == (1, 3, 4)
    assert len(list(enc.parameters())) == 2 * len(list(layer.parameters())) + 2


def test_embedding_and_padding_idx() -> None:
    emb = nn.Embedding(5, 3, padding_idx=0)
    idx = sp.tensor([[0, 2, 2], [4, 0, 1]])
    out = emb(idx)
    assert out.shape == (2, 3, 3)
    np.testing.assert_array_equal(out.detach().numpy()[0, 0], np.zeros(3))
    out.sum().backward()
    g = emb.weight.grad.numpy()
    np.testing.assert_array_equal(g[0], 0)
    np.testing.assert_array_equal(g[2], 2)
    np.testing.assert_array_equal(g[3], 0)


def test_batchnorm_running_stats_and_eval() -> None:
    bn = nn.BatchNorm2d(3, momentum=0.5).double()
    x = sp.tensor(np.random.default_rng(9).standard_normal((4, 3, 2, 2)) * 2 + 1)
    out = bn(x)
    a = x.numpy()
    mean = a.mean((0, 2, 3))
    var = a.var((0, 2, 3))
    np.testing.assert_allclose(
        out.detach().numpy(),
        (a - mean[None, :, None, None]) / np.sqrt(var[None, :, None, None] + 1e-5),
        rtol=1e-8,
    )
    np.testing.assert_allclose(bn.running_mean.numpy(), 0.5 * mean)
    np.testing.assert_allclose(bn.running_var.numpy(), 0.5 + 0.5 * var * 16 / 15)
    assert bn.num_batches_tracked.item() == 1
    bn.eval()
    out = bn(x)
    rm, rv = bn.running_mean.numpy(), bn.running_var.numpy()
    np.testing.assert_allclose(
        out.detach().numpy(),
        (a - rm[None, :, None, None]) / np.sqrt(rv[None, :, None, None] + 1e-5),
        rtol=1e-8,
    )


def test_group_norm_matches_numpy() -> None:
    x = np.random.default_rng(10).standard_normal((2, 4, 3))
    gn = nn.GroupNorm(2, 4).double()
    got = gn(sp.tensor(x)).detach().numpy()
    g = x.reshape(2, 2, -1)
    want = (g - g.mean(-1, keepdims=True)) / np.sqrt(g.var(-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(got, want.reshape(x.shape), rtol=1e-8)


def np_log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


@pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.3])
def test_cross_entropy_label_smoothing(smoothing) -> None:
    rng = np.random.default_rng(11)
    z = rng.standard_normal((5, 4))
    t = np.array([0, 3, 1, 1, 2])
    lp = np_log_softmax(z)
    nll = -lp[np.arange(5), t]
    smooth = -lp.mean(1)
    want = ((1 - smoothing) * nll + smoothing * smooth).mean()
    got = F.cross_entropy(sp.tensor(z), sp.tensor(t), label_smoothing=smoothing)
    assert math.isclose(got.item(), want, rel_tol=1e-12)
    probs = np.eye(4)[t]
    got_p = F.cross_entropy(sp.tensor(z), sp.tensor(probs), label_smoothing=smoothing)
    assert math.isclose(got_p.item(), want, rel_tol=1e-12)


def test_cross_entropy_weights_and_ignore_index() -> None:
    rng = np.random.default_rng(12)
    z = rng.standard_normal((6, 3))
    t = np.array([0, 2, -100, 1, 2, -100])
    w = np.array([1.0, 2.0, 0.5])
    lp = np_log_softmax(z)
    keep = t != -100
    tk = t[keep]
    want = -(w[tk] * lp[keep][np.arange(keep.sum()), tk]).sum() / w[tk].sum()
    got = F.cross_entropy(sp.tensor(z), sp.tensor(t), weight=sp.tensor(w))
    assert math.isclose(got.item(), want, rel_tol=1e-12)
    none = F.cross_entropy(sp.tensor(z), sp.tensor(t), reduction="none").numpy()
    assert none.shape == (6,) and none[2] == 0.0
    zt = sp.tensor(z, requires_grad=True)
    assert gradcheck(
        lambda a: F.cross_entropy(a, sp.tensor(t), weight=sp.tensor(w), label_smoothing=0.2), [zt]
    )


def test_cross_entropy_spatial() -> None:
    rng = np.random.default_rng(13)
    z = rng.standard_normal((2, 3, 4, 5))
    t = rng.integers(0, 3, (2, 4, 5))
    lp = np_log_softmax(np.moveaxis(z, 1, -1).reshape(-1, 3))
    want = -lp[np.arange(40), t.reshape(-1)].mean()
    assert math.isclose(F.cross_entropy(sp.tensor(z), sp.tensor(t)).item(), want, rel_tol=1e-12)


def test_regression_and_binary_losses() -> None:
    rng = np.random.default_rng(14)
    a, b = rng.standard_normal(6), rng.standard_normal(6)
    ta, tb = sp.tensor(a), sp.tensor(b)
    assert math.isclose(nn.MSELoss()(ta, tb).item(), ((a - b) ** 2).mean())
    assert math.isclose(nn.L1Loss(reduction="sum")(ta, tb).item(), np.abs(a - b).sum())
    d = np.abs(a - b)
    hub = np.where(d < 1, 0.5 * d**2, d - 0.5).mean()
    assert math.isclose(nn.HuberLoss()(ta, tb).item(), hub)
    p = np_sigmoid(a)
    y = (b > 0).astype(float)
    bce = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    assert math.isclose(nn.BCELoss()(sp.tensor(p), sp.tensor(y)).item(), bce, rel_tol=1e-10)
    assert math.isclose(nn.BCEWithLogitsLoss()(ta, sp.tensor(y)).item(), bce, rel_tol=1e-10)
    pw = 3.0
    bce_pw = -(pw * y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    got = nn.BCEWithLogitsLoss(pos_weight=pw)(ta, sp.tensor(y)).item()
    assert math.isclose(got, bce_pw, rel_tol=1e-10)
    lp = np.log(np.full(4, 0.25))
    q = np.array([0.1, 0.2, 0.3, 0.4])
    kl = (q * (np.log(q) - lp)).sum()
    assert math.isclose(nn.KLDivLoss(reduction="sum")(sp.tensor(lp), sp.tensor(q)).item(), kl)


def test_init_functions() -> None:
    sp.manual_seed(0)
    w = sp.zeros(200, 300)
    nn.init.xavier_uniform_(w)
    bound = math.sqrt(6 / 500)
    assert np.abs(w.numpy()).max() <= bound
    nn.init.kaiming_normal_(w, nonlinearity="relu")
    assert abs(w.numpy().std() - math.sqrt(2 / 300)) < 0.005
    nn.init.trunc_normal_(w, std=1.0, a=-0.5, b=0.5)
    assert np.abs(w.numpy()).max() <= 0.5
    q = sp.zeros(4, 6)
    nn.init.orthogonal_(q)
    np.testing.assert_allclose(q.numpy() @ q.numpy().T, np.eye(4), atol=1e-6)
    assert nn.init.calculate_gain("tanh") == 5 / 3


def test_clip_grad_norm_and_value() -> None:
    a = nn.Parameter(sp.zeros(2))
    b = nn.Parameter(sp.zeros(2))
    a.grad = sp.tensor([3.0, 0.0])
    b.grad = sp.tensor([0.0, 4.0])
    total = nn.utils.clip_grad_norm_([a, b], 1.0)
    assert math.isclose(total, 5.0, rel_tol=1e-6)
    np.testing.assert_allclose(a.grad.numpy(), [0.6, 0.0], rtol=1e-5)
    np.testing.assert_allclose(b.grad.numpy(), [0.0, 0.8], rtol=1e-5)
    nn.utils.clip_grad_value_([a, b], 0.7)
    np.testing.assert_allclose(b.grad.numpy(), [0.0, 0.7], rtol=1e-6)
    vec = nn.utils.parameters_to_vector([a, b])
    assert vec.shape == (4,)
    nn.utils.vector_to_parameters(sp.arange(4.0), [a, b])
    assert b.tolist() == [2.0, 3.0]


def test_compiled_transformer_matches_eager() -> None:
    sp.manual_seed(6)
    layer = nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True).double()
    layer.eval()
    x = sp.tensor(np.random.default_rng(15).standard_normal((2, 5, 8)))
    c = sp.compile(lambda a: layer(a, is_causal=True))
    np.testing.assert_allclose(
        c(x).numpy(), layer(x, is_causal=True).detach().numpy(), rtol=1e-12, atol=1e-12
    )
