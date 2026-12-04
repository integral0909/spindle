"""Shared type aliases."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]
Shape = tuple[int, ...]
Scalar = int | float | bool
ArrayLike = Any


def as_array(x: Any) -> Array:
    """Return ``x`` as a numpy array without copying when possible."""
    return np.asarray(x)
