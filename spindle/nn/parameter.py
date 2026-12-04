"""Trainable tensors."""

from __future__ import annotations

from typing import Any

import numpy as np

from spindle._dtype import get_default_dtype
from spindle._tensor import Tensor


class Parameter(Tensor):
    """A tensor that a :class:`~spindle.nn.Module` registers as trainable.

    Wrapping an existing tensor shares its storage.
    """

    __slots__ = ()

    def __init__(self, data: Any = None, requires_grad: bool = True) -> None:
        if data is None:
            arr = np.zeros((0,), dtype=get_default_dtype().np_dtype)
        elif isinstance(data, Tensor):
            arr = data._data
        else:
            arr = np.asarray(data)
            if arr.dtype.kind != "f":
                arr = arr.astype(get_default_dtype().np_dtype)
        self._init(arr)
        if requires_grad:
            self.requires_grad_(True)

    def __repr__(self) -> str:
        return "Parameter containing:\n" + super().__repr__()
