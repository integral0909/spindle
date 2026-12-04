"""The spindle file format."""

from __future__ import annotations

import os

import numpy as np
import pytest

import spindle as sp
import spindle.nn as nn
from spindle.serialization import MAGIC, load_metadata


def test_roundtrip_nested(tmp_path) -> None:
    obj = {
        "a": sp.tensor(np.arange(6, dtype=np.float32).reshape(2, 3)),
        "b": [sp.tensor([1, 2, 3]), {"c": sp.tensor(np.zeros((0, 4)))}],
        "d": (1, 2.5, "x", None, True),
        "e": {0: sp.tensor([True, False])},
        "f": np.arange(3, dtype=np.int32),
    }
    path = os.path.join(tmp_path, "obj.spdl")
    sp.save(obj, path, metadata={"note": "test"})
    back = sp.load(path)
    np.testing.assert_array_equal(back["a"].numpy(), obj["a"].numpy())
    assert back["a"].dtype == sp.float32
    assert back["b"][0].dtype == sp.int64
    assert back["b"][1]["c"].shape == (0, 4)
    assert back["d"] == (1, 2.5, "x", None, True)
    assert back["e"][0].tolist() == [True, False]
    assert back["f"].dtype == sp.int32
    assert load_metadata(path) == {"note": "test"}
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:8] == MAGIC


def test_data_is_aligned(tmp_path) -> None:
    path = os.path.join(tmp_path, "x.spdl")
    sp.save({"x": sp.ones(3), "y": sp.ones(5)}, path)
    import json
    import struct

    raw = open(path, "rb").read()
    _, hlen = struct.unpack("<IQ", raw[8:20])
    header = json.loads(raw[20 : 20 + hlen])
    for e in header["tensors"]:
        assert e["offset"] % 64 == 0


def test_module_state_dict_roundtrip(tmp_path) -> None:
    sp.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    net(sp.randn(8, 3))
    path = os.path.join(tmp_path, "net.spdl")
    sp.save(net.state_dict(), path)
    sp.manual_seed(1)
    other = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    other.load_state_dict(sp.load(path))
    x = sp.randn(5, 3)
    net.eval()
    other.eval()
    np.testing.assert_array_equal(net(x).detach().numpy(), other(x).detach().numpy())


def test_bad_files(tmp_path) -> None:
    path = os.path.join(tmp_path, "bad.spdl")
    with open(path, "wb") as f:
        f.write(b"not a spindle file at all")
    with pytest.raises(ValueError):
        sp.load(path)
    with pytest.raises(TypeError):
        sp.save({"x": object()}, path)
