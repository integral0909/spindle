"""Differentiable operations.

Every operation is a subclass of :class:`Function`. ``forward`` works on numpy
arrays and returns a numpy array. ``backward`` works on :class:`Tensor` values
and is itself written with differentiable operations, so gradients of
gradients come for free. ``jvp`` gives the forward-mode rule; when it is
missing the tangent is derived from ``backward`` by transposing the
vector-Jacobian product.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from spindle._typing import Array
from spindle.autograd import forward_ad as _fwd
from spindle.autograd.grad_mode import enable_grad, is_grad_enabled

if TYPE_CHECKING:
    from spindle._tensor import Tensor

#: Registry of every Function subclass by name. The test-suite uses it to
#: check that each differentiable op has a gradient check.
OP_REGISTRY: dict[str, type[Function]] = {}


class _Hooks:
    """Process wide hooks used by the tracer and the test coverage recorder."""

    tracer: Any = None
    apply_log: set[str] | None = None


hooks = _Hooks()


class Context:
    """Per-call storage shared by ``forward``, ``backward`` and ``jvp``.

    Ops may set any attribute on it. Tensors needed by ``backward`` must be
    saved with :meth:`save_inputs`, :meth:`save_output` or
    :meth:`save_for_backward` so that in-place changes to them are detected.
    """

    inputs: tuple[Any, ...]
    needs_input_grad: tuple[bool, ...]
    saving: bool
    _output: tuple[Tensor, int] | None

    def __init__(self) -> None:
        object.__setattr__(self, "inputs", ())
        object.__setattr__(self, "needs_input_grad", ())
        object.__setattr__(self, "saving", False)
        object.__setattr__(self, "_saved", [])
        object.__setattr__(self, "_save_input_idx", ())
        object.__setattr__(self, "_want_output", False)
        object.__setattr__(self, "_extra", ())
        object.__setattr__(self, "_output", None)
        object.__setattr__(self, "_released", False)

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    # -- saving -------------------------------------------------------------
    def save_inputs(self, *indices: int) -> None:
        """Mark positional inputs (by index) as needed by ``backward``."""
        self._save_input_idx = indices

    def save_output(self) -> None:
        """Mark the output as needed by ``backward``."""
        self._want_output = True

    def save_for_backward(self, *tensors: Tensor) -> None:
        """Save extra tensors (for custom functions)."""
        self._extra = tensors

    def _finalize(self, output: Tensor) -> None:
        saved: list[tuple[Tensor, int]] = []
        for i in self._save_input_idx:
            t = self.inputs[i]
            saved.append((t, t._version.value))
        self._saved = saved
        self._extra_saved = [(t, t._version.value) for t in self._extra]
        if self._want_output:
            self._output = (output, output._version.value)

    def _check(self, pair: tuple[Tensor, int]) -> Tensor:
        if self._released:
            raise RuntimeError(
                "trying to run backward through the graph a second time; "
                "pass retain_graph=True the first time"
            )
        t, version = pair
        if t._version.value != version:
            raise RuntimeError(
                "a tensor needed for gradient computation was modified by an in-place "
                f"operation (saved at version {version}, now at version {t._version.value})"
            )
        return t

    @property
    def saved_inputs(self) -> tuple[Tensor, ...]:
        return tuple(self._check(p) for p in self._saved)

    @property
    def saved_output(self) -> Tensor:
        if self._output is None:
            raise RuntimeError("output was not saved")
        return self._check(self._output)

    @property
    def saved_tensors(self) -> tuple[Tensor, ...]:
        return tuple(self._check(p) for p in self._extra_saved)

    def release(self) -> None:
        self._released = True
        self._saved = []
        self._extra_saved = []
        self._output = None


class Node:
    """A recorded operation in the backward graph. Each node has one output."""

    __slots__ = (
        "fn",
        "ctx",
        "next_edges",
        "pre_hooks",
        "retained",
        "shape",
        "dtype",
        "__weakref__",
    )

    def __init__(
        self,
        fn: type[Function] | None,
        ctx: Context | None,
        next_edges: list[Node | None],
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
    ) -> None:
        self.fn = fn
        self.ctx = ctx
        self.next_edges = next_edges
        self.pre_hooks: list[Callable[[Tensor], Tensor | None]] = []
        self.retained: Any = None
        self.shape = shape
        self.dtype = dtype

    def name(self) -> str:
        return f"{self.fn.__name__}Backward" if self.fn is not None else "Node"

    def __repr__(self) -> str:
        return f"<{self.name()}>"

    def register_hook(self, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle:
        """Run ``hook`` on the gradient flowing into this node's output."""
        self.pre_hooks.append(hook)
        return RemovableHandle(self.pre_hooks, hook)

    def apply(self, grad: Tensor) -> list[Tensor | None]:
        assert self.fn is not None and self.ctx is not None
        if self.ctx._released:
            raise RuntimeError(
                "trying to run backward through the graph a second time; "
                "pass retain_graph=True the first time"
            )
        res = self.fn.backward(self.ctx, grad)
        if not isinstance(res, tuple | list):
            res = (res,)
        out: list[Tensor | None] = list(res)
        n = len(self.next_edges)
        if len(out) < n:
            out.extend([None] * (n - len(out)))
        return out[:n]

    def release(self) -> None:
        if self.ctx is not None:
            self.ctx.release()


class AccumulateGrad(Node):
    """Terminal node that adds incoming gradients into a leaf's ``.grad``."""

    __slots__ = ("variable",)

    def __init__(self, variable: Tensor) -> None:
        super().__init__(None, None, [], variable.shape, variable._data.dtype)
        self.variable = variable

    def name(self) -> str:
        return "AccumulateGrad"


class RemovableHandle:
    """Handle returned by hook registration; call :meth:`remove` to undo."""

    def __init__(self, container: list[Any] | dict[Any, Any], item: Any) -> None:
        self._container = container
        self._item = item

    def remove(self) -> None:
        if isinstance(self._container, dict):
            self._container.pop(self._item, None)
        elif self._item in self._container:
            self._container.remove(self._item)


def edge_of(t: Tensor) -> Node:
    """Return the graph node that receives gradients for ``t``."""
    fn = t.grad_fn
    if fn is not None:
        return fn
    acc = t._accumulator
    if acc is None:
        acc = AccumulateGrad(t)
        t._accumulator = acc
    return acc


class Function:
    """Base class for differentiable operations.

    Subclasses implement ``forward(ctx, *args, **kwargs)`` on numpy arrays and
    ``backward(ctx, grad)`` on tensors, returning one gradient per positional
    argument (``None`` for arguments that are not tensors or need no grad).
    They may implement ``jvp(ctx, out, *tangents)`` for forward mode.
    """

    #: False for ops whose output never carries a gradient (comparisons...).
    differentiable: ClassVar[bool] = True
    #: True for ops whose output may share memory with the first input.
    is_view: ClassVar[bool] = False
    #: True for elementwise ops that the compiler may fuse.
    elementwise: ClassVar[bool] = False
    #: numpy ufunc implementing the op, used by the fusion code generator.
    ufunc: ClassVar[Any] = None
    #: Python expression template used by the fusion code generator.
    expr: ClassVar[str | None] = None
    #: False for ops that must not be folded or merged (random ops).
    pure: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.__name__.startswith("_"):
            OP_REGISTRY[f"{cls.__module__}.{cls.__qualname__}"] = cls

    @staticmethod
    def forward(ctx: Context, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    jvp: ClassVar[Callable[..., Any] | None] = None

    @classmethod
    def apply(cls, *args: Any, **kwargs: Any) -> Tensor:
        from spindle._tensor import Tensor

        ctx = Context()
        ctx.inputs = args
        grad_on = is_grad_enabled() and cls.differentiable
        needs = tuple(grad_on and isinstance(a, Tensor) and a._requires_grad for a in args)
        requires = any(needs)
        tangents: list[Tensor | None] | None = None
        if _fwd.active_level() >= 0 and cls.differentiable:
            tangents = [a._get_tangent() if isinstance(a, Tensor) else None for a in args]
            if all(t is None for t in tangents):
                tangents = None
        ctx.saving = requires or tangents is not None
        ctx.needs_input_grad = needs
        arrays = [a._data if isinstance(a, Tensor) else a for a in args]
        raw = cls.forward(ctx, *arrays, **kwargs)
        if isinstance(raw, Tensor):
            raw = raw._data
        out_arr: Array = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
        result = Tensor._wrap(out_arr)
        if hooks.apply_log is not None:
            hooks.apply_log.add(cls.__name__)
        if requires and out_arr.dtype.kind == "f":
            edges: list[Node | None] = [edge_of(a) if n else None for a, n in zip(args, needs)]
            node = Node(cls, ctx, edges, out_arr.shape, out_arr.dtype)
            result._grad_fn = node
            result._requires_grad = True
        if ctx.saving:
            ctx._finalize(result)
        if cls.is_view:
            src = args[0]
            if isinstance(src, Tensor) and np.may_share_memory(out_arr, src._data):
                _make_view(cls, result, src, args[1:], kwargs)
        if tangents is not None and out_arr.dtype.kind == "f":
            with _fwd.suspended():
                tan = _compute_tangent(cls, ctx, result, tangents)
            if tan is not None:
                result._set_tangent(tan)
        if hooks.tracer is not None:
            hooks.tracer.record(cls, args, kwargs, result)
        return result


def _make_view(
    cls: type[Function], out: Tensor, src: Tensor, rest: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    out._version = src._version
    root = src._base if src._base is not None else src
    prev = src._view_fn

    def view_fn(r: Tensor) -> Tensor:
        inner = prev(r) if prev is not None else r
        return cls.apply(inner, *rest, **kwargs)

    out._base = root
    out._view_fn = view_fn
    out._view_version = src._version.value


def _compute_tangent(
    cls: type[Function], ctx: Context, out: Tensor, tangents: list[Tensor | None]
) -> Tensor | None:
    from spindle._tensor import Tensor

    if cls.jvp is not None:
        return cls.jvp(ctx, out, *tangents)  # type: ignore[no-any-return]
    # Transpose the vector-Jacobian product: for u -> J^T u (linear in u),
    # the gradient of <J^T u, t> with respect to u is J t.
    from spindle.autograd.engine import grad as _grad

    keep = is_grad_enabled()
    u = Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
    u.requires_grad_(True)
    saved_flags = ctx.needs_input_grad
    ctx.needs_input_grad = tuple(t is not None for t in tangents)
    with enable_grad():
        node_out = cls.backward(ctx, u)
        if not isinstance(node_out, tuple | list):
            node_out = (node_out,)
        total: Tensor | None = None
        for g, t in zip(node_out, tangents):
            if g is None or t is None:
                continue
            term = (g * t).sum()
            total = term if total is None else total + term
    ctx.needs_input_grad = saved_flags
    if total is None or not total.requires_grad:
        return Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
    (res,) = _grad([total], [u], create_graph=keep, allow_unused=True)
    if res is None:
        return Tensor._wrap(np.zeros(out.shape, dtype=out._data.dtype))
    return res
