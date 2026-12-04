"""Global switches that turn graph recording on and off."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])


class _State(threading.local):
    def __init__(self) -> None:
        self.grad_enabled = True


_state = _State()


def is_grad_enabled() -> bool:
    """Return True when new operations are recorded for backward."""
    return _state.grad_enabled


def _set(mode: bool) -> None:
    _state.grad_enabled = mode


class _GradMode:
    """Context manager and decorator that sets grad mode for a block."""

    _mode: bool = True

    def __init__(self) -> None:
        self._stack: list[bool] = []

    def __enter__(self) -> None:
        self._stack.append(is_grad_enabled())
        _set(self._mode)

    def __exit__(self, *exc: object) -> None:
        _set(self._stack.pop())

    def __call__(self, fn: F) -> F:
        mode = self._mode

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            prev = is_grad_enabled()
            _set(mode)
            try:
                return fn(*args, **kwargs)
            finally:
                _set(prev)

        return cast(F, wrapper)


class no_grad(_GradMode):
    """Disable graph recording inside the block."""

    _mode = False


class enable_grad(_GradMode):
    """Enable graph recording inside the block."""

    _mode = True


class set_grad_enabled:
    """Set grad mode. Works as a call, a context manager or a decorator."""

    def __init__(self, mode: bool) -> None:
        self._prev = is_grad_enabled()
        self._mode = bool(mode)
        _set(self._mode)

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        _set(self._prev)
