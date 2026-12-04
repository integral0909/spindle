"""Tensor creation, dtypes, broadcasting, views and indexing (values only)."""

from __future__ import annotations

import numpy as np
import pytest

import spindle as sp


def test_creation_dtypes() -> None:
    assert sp.tensor([1.0, 2.0]).dtype == sp.float32
    assert sp.tensor([1, 2]).dtype == sp.int64
    assert sp.tensor([True, False]).dtype == sp.bool_
    assert sp.tensor(np.zeros(3)).dtype == sp.float64
    assert sp.tensor(np.zeros(3, dtype=np.int32)).dtype == sp.int32
    assert sp.tensor([1, 2], dtype=sp.float64).dtype == sp.float64
    assert sp.zeros(2, 3).shape == (2, 3)
    assert sp.ones((2, 3), dtype="float64").dtype == sp.float64
    assert sp.arange(5).tolist() == [0, 1, 2, 3, 4]
    assert sp.arange(0.0, 1.0, 0.5).dtype == sp.float32
    assert sp.full((2,), 3).dtype == sp.int64
    assert sp.full((2,), 3.0).dtype == sp.float32
    assert sp.eye(3).numpy().trace() == 3
    assert sp.linspace(0, 1, 5).shape == (5,)


def test_default_dtype_switch() -> None:
    sp.set_default_dtype(sp.float64)
    try:
        assert sp.tensor([1.0]).dtype == sp.float64
        assert sp.zeros(2).dtype == sp.float64
    finally:
        sp.set_default_dtype(sp.float32)
    with pytest.raises(TypeError):
        sp.set_default_dtype(sp.int64)


def test_unsupported_dtype() -> None:
    with pytest.raises(TypeError):
        sp.tensor(np.zeros(2, dtype=np.complex64))


def test_requires_grad_only_float() -> None:
    with pytest.raises(TypeError):
        sp.tensor([1, 2], requires_grad=True)


def test_type_promotion() -> None:
    a = sp.tensor([1.0], dtype=sp.float32)
    b = sp.tensor([1.0], dtype=sp.float64)
    assert (a + b).dtype == sp.float64
    assert (a + 1.5).dtype == sp.float32
    assert (sp.tensor([1, 2]) + 0.5).dtype == sp.float64
    assert (sp.tensor([1, 2]) / 2).dtype.is_floating


@pytest.mark.parametrize(
    ("sa", "sb"),
    [((2, 3), (3,)), ((4, 1, 3), (2, 1)), ((), (2, 2)), ((1,), (5, 1)), ((2, 1, 1), (1, 3, 4))],
)
def test_broadcasting_matches_numpy(sa, sb) -> None:
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(sa), rng.standard_normal(sb)
    for op in ("__add__", "__sub__", "__mul__", "__truediv__"):
        got = getattr(sp.tensor(a), op)(sp.tensor(b)).numpy()
        want = getattr(a, op)(b)
        np.testing.assert_allclose(got, want)


def test_reflected_numpy_ops_return_tensors() -> None:
    t = sp.tensor([1.0, 2.0])
    r = np.array([1.0, 1.0]) * t
    assert isinstance(r, sp.Tensor)
    assert (2.0 - t).tolist() == [1.0, 0.0]
    assert (2.0 ** sp.tensor([1.0, 2.0])).tolist() == [2.0, 4.0]


def test_basic_indexing_is_view() -> None:
    x = sp.arange(12).reshape(3, 4).clone()
    v = x[1]
    assert np.shares_memory(v.numpy(), x.numpy())
    v2 = x[:, 1:3]
    assert v2._base is x
    assert x.T._base is x
    assert x.reshape(4, 3)._base is x


def test_advanced_indexing_is_copy() -> None:
    x = sp.arange(12).reshape(3, 4)
    y = x[[0, 2]]
    assert not np.shares_memory(y.numpy(), x.numpy())
    np.testing.assert_array_equal(y.numpy(), x.numpy()[[0, 2]])
    m = x > 5
    np.testing.assert_array_equal(x[m].numpy(), x.numpy()[x.numpy() > 5])


@pytest.mark.parametrize(
    "key",
    [
        (1, slice(None)),
        (slice(None, None, -1),),
        (Ellipsis, 1),
        (None, 1),
        (slice(0, 3, 2), [0, 3]),
        ([0, 2], [1, 3]),
        (np.array([[0, 1], [2, 2]]),),
    ],
)
def test_indexing_matches_numpy(key) -> None:
    a = np.arange(24.0).reshape(3, 4, 2)
    np.testing.assert_array_equal(sp.tensor(a)[key].numpy(), a[key])


def test_setitem_and_views_share_writes() -> None:
    x = sp.zeros(3, 4)
    row = x[1]
    row[2] = 5.0
    assert x[1, 2].item() == 5.0
    x[0] = sp.tensor([1.0, 2.0, 3.0, 4.0])
    assert x[0].tolist() == [1.0, 2.0, 3.0, 4.0]
    x[:, 0] = 7.0
    assert x[:, 0].tolist() == [7.0, 7.0, 7.0]


def test_version_counter_shared_with_views() -> None:
    x = sp.zeros(4)
    v = x[1:3]
    d = x.detach()
    before = x._version.value
    v.add_(1.0)
    assert x._version.value == before + 1
    assert d._version is x._version
    np.testing.assert_array_equal(x.numpy(), [0, 1, 1, 0])


def test_expand_is_read_only() -> None:
    x = sp.zeros(1, 3).expand(2, 3)
    with pytest.raises(RuntimeError):
        x.add_(1.0)


def test_view_requires_compatible_strides() -> None:
    x = sp.arange(6.0).reshape(2, 3).T
    with pytest.raises(RuntimeError):
        x.view(6)
    assert x.reshape(6).tolist() == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]


def test_scalar_conversions() -> None:
    t = sp.tensor(3.5)
    assert float(t) == 3.5
    assert int(sp.tensor(3)) == 3
    assert bool(sp.tensor(True))
    assert [1, 2, 3][sp.tensor(1)] == 2
    with pytest.raises(ValueError):
        sp.tensor([1.0, 2.0]).item()


def test_repr() -> None:
    assert "tensor(" in repr(sp.tensor([1.0]))
    assert "requires_grad=True" in repr(sp.tensor([1.0], requires_grad=True))
    assert "dtype=spindle.float64" in repr(sp.tensor(np.zeros(1)))


def test_shape_helpers() -> None:
    x = sp.arange(24.0).reshape(2, 3, 4)
    assert x.permute(2, 0, 1).shape == (4, 2, 3)
    assert x.movedim(0, -1).shape == (3, 4, 2)
    assert x.flatten(1).shape == (2, 12)
    assert x.unsqueeze(0).shape == (1, 2, 3, 4)
    assert x[:, :1].squeeze(1).shape == (2, 4)
    assert [p.shape for p in x.split(2, 2)] == [(2, 3, 2), (2, 3, 2)]
    assert [p.shape for p in x.chunk(2, 1)] == [(2, 2, 4), (2, 1, 4)]
    assert sp.stack([x, x], 1).shape == (2, 2, 3, 4)
    assert sp.cat([x, x], -1).shape == (2, 3, 8)
    assert x.repeat(1, 2, 1).shape == (2, 6, 4)
    np.testing.assert_array_equal(x.flip(0).numpy(), x.numpy()[::-1])
    np.testing.assert_array_equal(x.roll(1, 2).numpy(), np.roll(x.numpy(), 1, 2))
    np.testing.assert_array_equal(
        sp.pad(sp.ones(2, 2), (1, 1)).numpy(), np.pad(np.ones((2, 2)), ((0, 0), (1, 1)))
    )


def test_reductions_match_numpy() -> None:
    a = np.random.default_rng(1).standard_normal((3, 4, 5))
    t = sp.tensor(a)
    np.testing.assert_allclose(t.sum((0, 2)).numpy(), a.sum((0, 2)))
    np.testing.assert_allclose(t.mean(1, keepdim=True).numpy(), a.mean(1, keepdims=True))
    np.testing.assert_allclose(t.var(2).numpy(), a.var(2, ddof=1))
    np.testing.assert_allclose(t.std(None, correction=0).numpy(), a.std())
    np.testing.assert_allclose(t.amax(1).numpy(), a.max(1))
    np.testing.assert_allclose(t.prod(0).numpy(), a.prod(0))
    np.testing.assert_allclose(t.cumsum(1).numpy(), a.cumsum(1))
    vals, idx = t.max(2)
    np.testing.assert_allclose(vals.numpy(), a.max(2))
    np.testing.assert_array_equal(idx.numpy(), a.argmax(2))
    np.testing.assert_allclose(t.norm().numpy(), np.linalg.norm(a))


def test_sort_and_topk() -> None:
    a = np.array([[3.0, 1.0, 2.0, 1.0], [0.0, -1.0, 5.0, 4.0]])
    vals, idx = sp.tensor(a).sort(1)
    np.testing.assert_array_equal(vals.numpy(), np.sort(a, 1))
    np.testing.assert_array_equal(idx.numpy(), np.argsort(a, 1, kind="stable"))
    vals, idx = sp.tensor(a).sort(1, descending=True)
    np.testing.assert_array_equal(vals.numpy(), -np.sort(-a, 1))
    assert idx.numpy()[0].tolist() == [0, 2, 1, 3]
    v, i = sp.tensor(a).topk(2)
    assert v.tolist() == [[3.0, 2.0], [5.0, 4.0]]
    assert i.tolist() == [[0, 2], [2, 3]]
    v, i = sp.tensor(a).topk(1, largest=False)
    assert v.tolist() == [[1.0], [-1.0]]


def test_comparisons_and_logical() -> None:
    a = sp.tensor([1.0, 2.0, 3.0])
    assert (a > 1.5).tolist() == [False, True, True]
    assert ((a > 1) & (a < 3)).tolist() == [False, True, False]
    assert (~(a == 2.0)).tolist() == [True, False, True]
    assert sp.isnan(sp.tensor([float("nan"), 1.0])).tolist() == [True, False]
    assert (a != 2.0).any().item()
    assert not (a > 5).any().item()


def test_linalg_values() -> None:
    rng = np.random.default_rng(2)
    a = rng.standard_normal((3, 3)) + 3 * np.eye(3)
    b = rng.standard_normal((3, 2))
    np.testing.assert_allclose(sp.inv(sp.tensor(a)).numpy(), np.linalg.inv(a))
    np.testing.assert_allclose(sp.det(sp.tensor(a)).numpy(), np.linalg.det(a))
    np.testing.assert_allclose(sp.solve(sp.tensor(a), sp.tensor(b)).numpy(), np.linalg.solve(a, b))
    np.testing.assert_allclose(sp.einsum("ij,jk->ik", sp.tensor(a), sp.tensor(b)).numpy(), a @ b)
    np.testing.assert_allclose(
        sp.einsum("...ij->...ji", sp.tensor(rng.standard_normal((2, 3, 4)))).shape, (2, 4, 3)
    )
    s = a @ a.T
    np.testing.assert_allclose(sp.cholesky(sp.tensor(s)).numpy(), np.linalg.cholesky(s))
