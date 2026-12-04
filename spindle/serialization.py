"""Saving and loading tensors in spindle's own file format.

Layout of a file::

    8 bytes   magic  b"SPINDLE\\0"
    4 bytes   format version (little endian uint32)
    8 bytes   header length N (little endian uint64)
    N bytes   JSON header (UTF-8)
    padding   to a multiple of 64 bytes
    data      raw little endian arrays, each starting at a 64 byte boundary

The header holds a JSON tree mirroring the saved object. Tensors in the tree
are replaced by ``{"__tensor__": i}`` and described in the ``tensors`` list
by dtype, shape, offset (relative to the start of the data section) and
byte count. Other values must be JSON types.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor

MAGIC = b"SPINDLE\x00"
VERSION = 1
ALIGN = 64


def _pad(n: int) -> int:
    return (-n) % ALIGN


def _encode(obj: Any, arrays: list[np.ndarray[Any, Any]]) -> Any:
    if isinstance(obj, Tensor | np.ndarray):
        arr = obj._data if isinstance(obj, Tensor) else obj
        _dtype.from_numpy_dtype(arr.dtype)
        arrays.append(arr if arr.flags.c_contiguous else arr.copy(order="C"))
        return {"__tensor__": len(arrays) - 1}
    if isinstance(obj, dict):
        for k in obj:
            if not isinstance(k, str | int):
                raise TypeError(f"dict keys must be str or int, got {type(k).__name__}")
        if any(isinstance(k, int) for k in obj):
            return {"__intkeys__": [[k, _encode(v, arrays)] for k, v in obj.items()]}
        return {k: _encode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        enc = [_encode(v, arrays) for v in obj]
        return {"__tuple__": enc} if isinstance(obj, tuple) else enc
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    raise TypeError(f"cannot save value of type {type(obj).__name__}")


def _decode(obj: Any, arrays: list[Tensor]) -> Any:
    if isinstance(obj, dict):
        if "__tensor__" in obj and len(obj) == 1:
            return arrays[obj["__tensor__"]]
        if "__tuple__" in obj and len(obj) == 1:
            return tuple(_decode(v, arrays) for v in obj["__tuple__"])
        if "__intkeys__" in obj and len(obj) == 1:
            return {k: _decode(v, arrays) for k, v in obj["__intkeys__"]}
        return {k: _decode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v, arrays) for v in obj]
    return obj


def save(obj: Any, path: str | os.PathLike[str], metadata: dict[str, Any] | None = None) -> None:
    """Write ``obj`` (tensors inside dicts, lists and JSON values) to ``path``."""
    arrays: list[np.ndarray[Any, Any]] = []
    tree = _encode(obj, arrays)
    entries = []
    offset = 0
    for a in arrays:
        nbytes = int(a.nbytes)
        entries.append(
            {
                "dtype": _dtype.from_numpy_dtype(a.dtype).name,
                "shape": list(a.shape),
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        offset += nbytes + _pad(nbytes)
    header = json.dumps(
        {
            "format": "spindle",
            "version": VERSION,
            "metadata": metadata or {},
            "tree": tree,
            "tensors": entries,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    prefix = MAGIC + struct.pack("<IQ", VERSION, len(header))
    with open(path, "wb") as f:
        f.write(prefix)
        f.write(header)
        f.write(b"\x00" * _pad(len(prefix) + len(header)))
        for a in arrays:
            le = a.astype(a.dtype.newbyteorder("<"), copy=False)
            data = le.tobytes()
            f.write(data)
            f.write(b"\x00" * _pad(len(data)))


def _read(path: str | os.PathLike[str]) -> tuple[dict[str, Any], list[Tensor]]:
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != MAGIC:
        raise ValueError(f"{os.fspath(path)} is not a spindle file")
    version, hlen = struct.unpack("<IQ", raw[8:20])
    if version > VERSION:
        raise ValueError(f"file format version {version} is newer than supported ({VERSION})")
    header = json.loads(raw[20 : 20 + hlen].decode("utf-8"))
    start = 20 + hlen
    start += _pad(start)
    tensors = []
    for e in header["tensors"]:
        d = _dtype.resolve(e["dtype"])
        assert d is not None
        lo = start + e["offset"]
        buf = raw[lo : lo + e["nbytes"]]
        if len(buf) != e["nbytes"]:
            raise ValueError("file is truncated")
        arr = np.frombuffer(buf, dtype=d.np_dtype.newbyteorder("<")).astype(d.np_dtype)
        tensors.append(Tensor._wrap(arr.reshape(tuple(e["shape"]))))
    return header, tensors


def load(path: str | os.PathLike[str]) -> Any:
    """Read an object written by :func:`save`."""
    header, tensors = _read(path)
    return _decode(header["tree"], tensors)


def load_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    header, _ = _read(path)
    meta: dict[str, Any] = header.get("metadata", {})
    return meta
