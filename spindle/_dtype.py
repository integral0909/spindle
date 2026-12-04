"""Data types.

A :class:`DType` wraps a numpy dtype. Only a fixed set of dtypes is supported.
Floating dtypes can carry gradients; integer and bool dtypes cannot.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class DType:
    """A tensor element type."""

    __slots__ = ("name", "np_dtype", "is_floating", "itemsize")

    def __init__(self, name: str, np_dtype: np.dtype[Any]) -> None:
        self.name = name
        self.np_dtype = np_dtype
        self.is_floating = np_dtype.kind == "f"
        self.itemsize = np_dtype.itemsize

    def __repr__(self) -> str:
        return f"spindle.{self.name}"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DType):
            return self.name == other.name
        return False

    def __hash__(self) -> int:
        return hash(self.name)


float32 = DType("float32", np.dtype(np.float32))
float64 = DType("float64", np.dtype(np.float64))
int8 = DType("int8", np.dtype(np.int8))
int16 = DType("int16", np.dtype(np.int16))
int32 = DType("int32", np.dtype(np.int32))
int64 = DType("int64", np.dtype(np.int64))
uint8 = DType("uint8", np.dtype(np.uint8))
bool_ = DType("bool", np.dtype(np.bool_))

ALL_DTYPES = (float32, float64, int8, int16, int32, int64, uint8, bool_)
_BY_NAME = {d.name: d for d in ALL_DTYPES}
_BY_NP = {d.np_dtype: d for d in ALL_DTYPES}

_default_float: DType = float32


def get_default_dtype() -> DType:
    """Return the dtype used for Python floats and new float tensors."""
    return _default_float


def set_default_dtype(dtype: DType) -> None:
    """Set the default float dtype. Only float32 and float64 are allowed."""
    global _default_float
    if dtype not in (float32, float64):
        raise TypeError(f"default dtype must be float32 or float64, got {dtype}")
    _default_float = dtype


def from_numpy_dtype(dt: np.dtype[Any]) -> DType:
    """Map a numpy dtype to a spindle dtype."""
    found = _BY_NP.get(np.dtype(dt))
    if found is None:
        raise TypeError(f"unsupported numpy dtype {dt}")
    return found


def resolve(dtype: Any) -> DType | None:
    """Turn a user supplied dtype (DType, name, numpy dtype or type) into a DType."""
    if dtype is None:
        return None
    if isinstance(dtype, DType):
        return dtype
    if isinstance(dtype, str):
        if dtype in _BY_NAME:
            return _BY_NAME[dtype]
        return from_numpy_dtype(np.dtype(dtype))
    if dtype is float:
        return _default_float
    if dtype is int:
        return int64
    if dtype is bool:
        return bool_
    return from_numpy_dtype(np.dtype(dtype))
