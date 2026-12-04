"""Functions that create tensors."""

from __future__ import annotations

from typing import Any

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor


def _shape(size: tuple[Any, ...]) -> tuple[int, ...]:
    if len(size) == 1 and isinstance(size[0], tuple | list):
        return tuple(int(s) for s in size[0])
    return tuple(int(s) for s in size)


def _float(dtype: Any) -> np.dtype[Any]:
    return (_dtype.resolve(dtype) or _dtype.get_default_dtype()).np_dtype


def tensor(data: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    """Create a tensor by copying ``data``."""
    return Tensor(data, dtype=dtype, requires_grad=requires_grad)


def as_tensor(data: Any, dtype: Any = None) -> Tensor:
    """Wrap ``data`` without copying when it is already a matching numpy array."""
    if isinstance(data, Tensor):
        return data if dtype is None else data.astype(dtype)
    if isinstance(data, np.ndarray) and dtype is None:
        return from_numpy(data)
    return Tensor(data, dtype=dtype)


def from_numpy(arr: Any) -> Tensor:
    """Wrap a numpy array. The tensor shares memory with it."""
    a = np.asarray(arr)
    _dtype.from_numpy_dtype(a.dtype)
    return Tensor._wrap(a)


def zeros(*size: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    return Tensor._wrap(np.zeros(_shape(size), dtype=_float(dtype))).requires_grad_(requires_grad)


def ones(*size: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    return Tensor._wrap(np.ones(_shape(size), dtype=_float(dtype))).requires_grad_(requires_grad)


def empty(*size: Any, dtype: Any = None) -> Tensor:
    return Tensor._wrap(np.empty(_shape(size), dtype=_float(dtype)))


def full(size: Any, fill_value: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    shape = (int(size),) if isinstance(size, int) else tuple(int(s) for s in size)
    d = _dtype.resolve(dtype)
    if d is None:
        d = _dtype.get_default_dtype() if isinstance(fill_value, float) else None
    arr = np.full(shape, fill_value, dtype=None if d is None else d.np_dtype)
    if d is None and arr.dtype.kind == "i":
        arr = arr.astype(np.int64)
    return Tensor._wrap(arr).requires_grad_(requires_grad)


def zeros_like(x: Tensor, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    d = _dtype.resolve(dtype)
    arr = np.zeros(x.shape, dtype=x._data.dtype if d is None else d.np_dtype)
    return Tensor._wrap(arr).requires_grad_(requires_grad)


def ones_like(x: Tensor, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    d = _dtype.resolve(dtype)
    arr = np.ones(x.shape, dtype=x._data.dtype if d is None else d.np_dtype)
    return Tensor._wrap(arr).requires_grad_(requires_grad)


def full_like(x: Tensor, fill_value: Any, dtype: Any = None) -> Tensor:
    d = _dtype.resolve(dtype)
    arr = np.full(x.shape, fill_value, dtype=x._data.dtype if d is None else d.np_dtype)
    return Tensor._wrap(arr)


def arange(start: Any, end: Any = None, step: Any = 1, dtype: Any = None) -> Tensor:
    if end is None:
        start, end = 0, start
    d = _dtype.resolve(dtype)
    arr = np.arange(start, end, step)
    if d is not None:
        arr = arr.astype(d.np_dtype)
    elif arr.dtype.kind == "f":
        arr = arr.astype(_dtype.get_default_dtype().np_dtype)
    else:
        arr = arr.astype(np.int64)
    return Tensor._wrap(arr)


def linspace(start: float, end: float, steps: int, dtype: Any = None) -> Tensor:
    return Tensor._wrap(np.linspace(start, end, steps).astype(_float(dtype)))


def eye(n: int, m: int | None = None, dtype: Any = None) -> Tensor:
    return Tensor._wrap(np.eye(n, m, dtype=_float(dtype)))
