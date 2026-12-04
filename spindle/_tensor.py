"""The :class:`Tensor` type.

A tensor holds a numpy array plus the bookkeeping that reverse-mode and
forward-mode differentiation need: the node that produced it, a shared version
counter for in-place hazard detection, and view information.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from spindle import _dtype
from spindle._dtype import DType
from spindle._typing import Array, Shape
from spindle.autograd import forward_ad as _fwd
from spindle.autograd.function import AccumulateGrad, Node, RemovableHandle
from spindle.autograd.grad_mode import is_grad_enabled

_int = int
_float = float
_bool = bool


class _Version:
    """Counter shared by a tensor, its views and detached aliases."""

    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value = 0


def _to_array(data: Any, dtype: DType | None) -> Array:
    if isinstance(data, Tensor):
        arr = data._data.copy()
    elif isinstance(data, np.ndarray):
        arr = data.copy()
    else:
        arr = np.array(data)
    if dtype is not None:
        return np.asarray(arr.astype(dtype.np_dtype, copy=False))
    kind = arr.dtype.kind
    if kind == "f":
        if arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float32)
        if not isinstance(data, np.ndarray | Tensor) and arr.dtype == np.float64:
            arr = arr.astype(_dtype.get_default_dtype().np_dtype)
    elif kind == "i":
        if arr.dtype not in (np.int8, np.int16, np.int32, np.int64):
            arr = arr.astype(np.int64)
        if not isinstance(data, np.ndarray | Tensor):
            arr = arr.astype(np.int64)
    elif kind == "u":
        if arr.dtype != np.uint8:
            arr = arr.astype(np.int64)
    elif kind == "b":
        pass
    elif kind == "O" and arr.size == 0:
        arr = arr.astype(_dtype.get_default_dtype().np_dtype)
    else:
        raise TypeError(f"cannot make a tensor from data of numpy dtype {arr.dtype}")
    if arr.size == 0 and arr.dtype.kind == "f" and not isinstance(data, np.ndarray | Tensor):
        arr = arr.astype(_dtype.get_default_dtype().np_dtype)
    return np.asarray(arr)


class Tensor:
    """An n-dimensional array that records operations for differentiation."""

    __slots__ = (
        "_data",
        "_requires_grad",
        "grad",
        "_grad_fn",
        "_version",
        "_base",
        "_view_fn",
        "_view_version",
        "_accumulator",
        "_tangents",
        "_retains_grad",
        "__weakref__",
    )

    # Make numpy defer to our reflected operators (ndarray * Tensor -> Tensor).
    __array_ufunc__ = None
    __array_priority__ = 1000

    _data: Array
    _requires_grad: _bool
    grad: Tensor | None
    _grad_fn: Node | None
    _version: _Version
    _base: Tensor | None
    _view_fn: Callable[[Tensor], Tensor] | None
    _view_version: _int
    _accumulator: AccumulateGrad | None
    _tangents: dict[_int, Tensor] | None
    _retains_grad: _bool

    def __init__(self, data: Any, dtype: Any = None, requires_grad: _bool = False) -> None:
        self._init(_to_array(data, _dtype.resolve(dtype)))
        if requires_grad:
            self.requires_grad_(True)

    def _init(self, arr: Array) -> None:
        self._data = arr
        self._requires_grad = False
        self.grad = None
        self._grad_fn = None
        self._version = _Version()
        self._base = None
        self._view_fn = None
        self._view_version = 0
        self._accumulator = None
        self._tangents = None
        self._retains_grad = False

    @classmethod
    def _wrap(cls, arr: Array) -> Tensor:
        t = Tensor.__new__(Tensor)
        t._init(arr)
        return t

    # -- basic properties ------------------------------------------------------
    @property
    def data(self) -> Array:
        """The underlying numpy array (shared, not copied)."""
        return self._data

    @property
    def shape(self) -> Shape:
        return tuple(self._data.shape)

    @property
    def ndim(self) -> _int:
        return _int(self._data.ndim)

    @property
    def dtype(self) -> DType:
        return _dtype.from_numpy_dtype(self._data.dtype)

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def itemsize(self) -> _int:
        return _int(self._data.itemsize)

    def numel(self) -> _int:
        return _int(self._data.size)

    def size(self, dim: _int | None = None) -> Any:
        if dim is None:
            return self.shape
        return self.shape[dim]

    def dim(self) -> _int:
        return self.ndim

    def stride(self) -> tuple[_int, ...]:
        """Strides in elements (not bytes)."""
        return tuple(s // self._data.itemsize for s in self._data.strides)

    def is_contiguous(self) -> _bool:
        return _bool(self._data.flags["C_CONTIGUOUS"])

    def numpy(self) -> Array:
        """Return the data as a numpy array that shares memory with the tensor."""
        if self._requires_grad and is_grad_enabled():
            raise RuntimeError("call .detach().numpy() on a tensor that requires grad")
        return self._data

    def item(self) -> Any:
        if self._data.size != 1:
            raise ValueError("only one-element tensors can be converted to Python scalars")
        return self._data.reshape(()).item()

    def tolist(self) -> Any:
        return self._data.tolist()

    def __len__(self) -> _int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return _int(self._data.shape[0])

    def __iter__(self) -> Iterator[Tensor]:
        for i in range(len(self)):
            yield self[i]

    def __bool__(self) -> _bool:
        return _bool(self.item())

    def __float__(self) -> _float:
        return _float(self.item())

    def __int__(self) -> _int:
        return _int(self.item())

    def __index__(self) -> _int:
        if self._data.dtype.kind not in "iu" or self._data.size != 1:
            raise TypeError("only integer scalar tensors can be used as an index")
        return _int(self.item())

    def __repr__(self) -> str:
        body = np.array2string(self._data, separator=", ", precision=4, prefix="tensor(")
        extra = ""
        if self._data.dtype != _dtype.get_default_dtype().np_dtype and self._data.dtype.kind == "f":
            extra += f", dtype={self.dtype}"
        elif self._data.dtype.kind != "f" and self._data.dtype not in (np.int64, np.bool_):
            extra += f", dtype={self.dtype}"
        if self._grad_fn is not None:
            extra += f", grad_fn=<{self._grad_fn.name()}>"
        elif self._requires_grad:
            extra += ", requires_grad=True"
        return f"tensor({body}{extra})"

    __hash__ = object.__hash__

    # -- autograd state ----------------------------------------------------------
    @property
    def requires_grad(self) -> _bool:
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value: _bool) -> None:
        self.requires_grad_(value)

    def requires_grad_(self, requires_grad: _bool = True) -> Tensor:
        if requires_grad and self._data.dtype.kind != "f":
            raise TypeError("only floating point tensors can require gradients")
        if not requires_grad and self._grad_fn is not None:
            raise RuntimeError("requires_grad can only be turned off on leaf tensors")
        self._requires_grad = _bool(requires_grad)
        return self

    @property
    def grad_fn(self) -> Node | None:
        base = self._base
        if base is not None and self._view_version != self._version.value:
            # The storage changed through another alias; rebuild this view's
            # history from its base so gradients flow through the change.
            self._view_version = self._version.value
            if base._requires_grad and self._view_fn is not None:
                from spindle.autograd.grad_mode import enable_grad

                with enable_grad():
                    regen = self._view_fn(base)
                self._grad_fn = regen._grad_fn
                self._requires_grad = True
        return self._grad_fn

    @property
    def is_leaf(self) -> _bool:
        return self.grad_fn is None

    def retain_grad(self) -> None:
        """Keep ``.grad`` for a non-leaf tensor after backward."""
        fn = self.grad_fn
        if fn is None:
            return
        fn.retained = weakref.ref(self)
        self._retains_grad = True

    def register_hook(self, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle:
        """Call ``hook(grad)`` when the gradient for this tensor is computed.

        The hook may return a replacement gradient.
        """
        if not self._requires_grad:
            raise RuntimeError("cannot register a hook on a tensor that does not require grad")
        from spindle.autograd.function import edge_of

        return edge_of(self).register_hook(hook)

    def backward(
        self,
        gradient: Tensor | None = None,
        retain_graph: _bool | None = None,
        create_graph: _bool = False,
        inputs: Sequence[Tensor] | None = None,
    ) -> None:
        """Accumulate the gradient of this tensor into the leaves' ``.grad``."""
        from spindle.autograd.engine import backward as _backward

        _backward(self, gradient, retain_graph, create_graph, inputs)

    def detach(self) -> Tensor:
        """Return a tensor sharing storage but cut from the graph."""
        out = Tensor._wrap(self._data)
        out._version = self._version
        from spindle.autograd.function import hooks

        if hooks.tracer is not None:
            hooks.tracer.alias(out, self)
        return out

    def __deepcopy__(self, memo: dict[_int, Any]) -> Tensor:
        out = type(self).__new__(type(self))
        out._init(self._data.copy())
        out._requires_grad = self._requires_grad and self._grad_fn is None
        memo[id(self)] = out
        return out

    def __reduce__(self) -> Any:
        return (_rebuild, (type(self), self._data, self._requires_grad and self._grad_fn is None))

    def detach_(self) -> Tensor:
        self._grad_fn = None
        self._requires_grad = False
        self._base = None
        self._view_fn = None
        return self

    def view_as_self(self) -> Tensor:
        """Return a new tensor object aliasing this one (used by forward AD)."""
        return _ops.alias(self)

    # -- forward AD --------------------------------------------------------------
    def _get_tangent(self) -> Tensor | None:
        if self._tangents is None:
            return None
        return self._tangents.get(_fwd.active_level())

    def _replace_tangent(self, t: Tensor | None) -> None:
        level = _fwd.active_level()
        if t is None:
            if self._tangents is not None:
                self._tangents.pop(level, None)
            return
        if self._tangents is None:
            self._tangents = {}
        self._tangents[level] = t

    def detach_like(self) -> Tensor:
        """A detached alias that keeps the forward-mode tangent."""
        out = self.detach()
        out._tangents = self._tangents
        return out

    def _set_tangent(self, t: Tensor) -> None:
        if self._tangents is None:
            self._tangents = {}
        self._tangents[_fwd.active_level()] = t

    # -- conversion ----------------------------------------------------------------
    def astype(self, dtype: Any) -> Tensor:
        """Cast to ``dtype``. Differentiable between floating dtypes."""
        d = _dtype.resolve(dtype)
        assert d is not None
        if d.np_dtype == self._data.dtype:
            return self
        return _ops.cast(self, d)

    def to(self, dtype: Any) -> Tensor:
        return self.astype(dtype)

    def float(self) -> Tensor:
        return self.astype(_dtype.float32)

    def double(self) -> Tensor:
        return self.astype(_dtype.float64)

    def long(self) -> Tensor:
        return self.astype(_dtype.int64)

    def int(self) -> Tensor:
        return self.astype(_dtype.int32)

    def bool(self) -> Tensor:
        return self.astype(_dtype.bool_)

    def clone(self) -> Tensor:
        return _ops.clone(self)

    def contiguous(self) -> Tensor:
        if self.is_contiguous():
            return self
        return _ops.clone(self)

    # -- in-place machinery --------------------------------------------------------
    def _check_inplace(self) -> None:
        if not is_grad_enabled():
            return
        if self._requires_grad and self._grad_fn is None and self._base is None:
            raise RuntimeError(
                "a leaf tensor that requires grad is being used in an in-place operation"
            )
        base = self._base
        if base is not None and base._requires_grad and base._grad_fn is None:
            raise RuntimeError(
                "a view of a leaf tensor that requires grad is being used in an in-place operation"
            )

    def _inplace(self, compute: Callable[[Tensor], Tensor]) -> Tensor:
        """Run ``compute(self)`` out of place and write the result into ``self``."""
        self._check_inplace()
        if is_grad_enabled() and self._requires_grad:
            # Work on a differentiable copy so that ops which save their input
            # keep the old values once the result is written back.
            new = compute(_ops.clone(self))
        else:
            new = compute(self)
        if tuple(new.shape) != self.shape:
            new = _ops.expand(new, self.shape)
        if not self._data.flags.writeable:
            raise RuntimeError("cannot write into a read-only (expanded) tensor")
        from spindle.autograd.function import hooks

        if hooks.tracer is not None:
            hooks.tracer.inplace(self, new)
        np.copyto(self._data, new._data, casting="unsafe")
        self._version.value += 1
        grad_on = is_grad_enabled()
        fwd_on = _fwd.active_level() >= 0
        base = self._base
        if base is None:
            if grad_on:
                if new._requires_grad:
                    self._grad_fn = new._grad_fn
                    self._requires_grad = True
                elif self._grad_fn is not None:
                    # Fully overwritten by a value without history.
                    self._grad_fn = None
                    self._requires_grad = False
            if fwd_on:
                self._replace_tangent(new._get_tangent())
            return self
        need_grad = grad_on and (base._requires_grad or new._requires_grad)
        need_fwd = fwd_on and (new._get_tangent() is not None or base._get_tangent() is not None)
        if need_grad or need_fwd:
            assert self._view_fn is not None
            if not grad_on:
                from spindle.autograd.grad_mode import enable_grad

                with enable_grad():
                    rebased = _ops.copy_slices(base.detach_like(), new, self._view_fn)
            else:
                rebased = _ops.copy_slices(base, new, self._view_fn)
            if need_grad:
                base._grad_fn = rebased._grad_fn
                base._requires_grad = True
                # Force the view to rebuild its history from the new base.
                self._view_version = -1
            if fwd_on:
                base._replace_tangent(rebased._get_tangent())
                self._replace_tangent(new._get_tangent())
        return self

    def __setitem__(self, key: Any, value: Any) -> None:
        self._inplace(lambda t: _ops.index_set(t, key, value))

    def add_(self, other: Any, alpha: _float = 1.0) -> Tensor:
        if alpha != 1.0:
            return self._inplace(lambda t: _ops.add(t, _ops.mul(other, alpha)))
        return self._inplace(lambda t: _ops.add(t, other))

    def sub_(self, other: Any, alpha: _float = 1.0) -> Tensor:
        if alpha != 1.0:
            return self._inplace(lambda t: _ops.sub(t, _ops.mul(other, alpha)))
        return self._inplace(lambda t: _ops.sub(t, other))

    def mul_(self, other: Any) -> Tensor:
        return self._inplace(lambda t: _ops.mul(t, other))

    def div_(self, other: Any) -> Tensor:
        return self._inplace(lambda t: _ops.div(t, other))

    def pow_(self, other: Any) -> Tensor:
        return self._inplace(lambda t: _ops.pow(t, other))

    def neg_(self) -> Tensor:
        return self._inplace(lambda t: _ops.neg(t))

    def clamp_(self, min: Any = None, max: Any = None) -> Tensor:
        return self._inplace(lambda t: _ops.clamp(t, min, max))

    def relu_(self) -> Tensor:
        return self._inplace(lambda t: _ops.relu(t))

    def exp_(self) -> Tensor:
        return self._inplace(lambda t: _ops.exp(t))

    def masked_fill_(self, mask: Any, value: Any) -> Tensor:
        return self._inplace(lambda t: _ops.masked_fill(t, mask, value))

    def copy_(self, src: Any) -> Tensor:
        return self._inplace(lambda t: _ops.cast(_as_tensor_like(src, t), t.dtype))

    def fill_(self, value: Any) -> Tensor:
        return self._inplace(lambda t: _ops.cast(_as_tensor_like(value, t), t.dtype))

    def zero_(self) -> Tensor:
        return self.fill_(0.0)

    def __iadd__(self, other: Any) -> Tensor:
        return self.add_(other)

    def __isub__(self, other: Any) -> Tensor:
        return self.sub_(other)

    def __imul__(self, other: Any) -> Tensor:
        return self.mul_(other)

    def __itruediv__(self, other: Any) -> Tensor:
        return self.div_(other)

    # -- arithmetic ------------------------------------------------------------------
    def __add__(self, other: Any) -> Tensor:
        return _ops.add(self, other)

    def __radd__(self, other: Any) -> Tensor:
        return _ops.add(other, self)

    def __sub__(self, other: Any) -> Tensor:
        return _ops.sub(self, other)

    def __rsub__(self, other: Any) -> Tensor:
        return _ops.sub(other, self)

    def __mul__(self, other: Any) -> Tensor:
        return _ops.mul(self, other)

    def __rmul__(self, other: Any) -> Tensor:
        return _ops.mul(other, self)

    def __truediv__(self, other: Any) -> Tensor:
        return _ops.div(self, other)

    def __rtruediv__(self, other: Any) -> Tensor:
        return _ops.div(other, self)

    def __floordiv__(self, other: Any) -> Tensor:
        return _ops.floor_divide(self, other)

    def __mod__(self, other: Any) -> Tensor:
        return _ops.remainder(self, other)

    def __pow__(self, other: Any) -> Tensor:
        return _ops.pow(self, other)

    def __rpow__(self, other: Any) -> Tensor:
        return _ops.pow(other, self)

    def __matmul__(self, other: Any) -> Tensor:
        return _ops.matmul(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:
        return _ops.matmul(other, self)

    def __neg__(self) -> Tensor:
        return _ops.neg(self)

    def __pos__(self) -> Tensor:
        return self

    def __abs__(self) -> Tensor:
        return _ops.abs(self)

    def __invert__(self) -> Tensor:
        return _ops.logical_not(self)

    def __and__(self, other: Any) -> Tensor:
        return _ops.logical_and(self, other)

    def __or__(self, other: Any) -> Tensor:
        return _ops.logical_or(self, other)

    def __xor__(self, other: Any) -> Tensor:
        return _ops.logical_xor(self, other)

    def __eq__(self, other: Any) -> Tensor:  # type: ignore[override]
        return _ops.eq(self, other)

    def __ne__(self, other: Any) -> Tensor:  # type: ignore[override]
        return _ops.ne(self, other)

    def __lt__(self, other: Any) -> Tensor:
        return _ops.lt(self, other)

    def __le__(self, other: Any) -> Tensor:
        return _ops.le(self, other)

    def __gt__(self, other: Any) -> Tensor:
        return _ops.gt(self, other)

    def __ge__(self, other: Any) -> Tensor:
        return _ops.ge(self, other)

    def __getitem__(self, key: Any) -> Tensor:
        return _ops.getitem(self, key)

    # -- elementwise methods ---------------------------------------------------------
    def add(self, other: Any) -> Tensor:
        return _ops.add(self, other)

    def sub(self, other: Any) -> Tensor:
        return _ops.sub(self, other)

    def mul(self, other: Any) -> Tensor:
        return _ops.mul(self, other)

    def div(self, other: Any) -> Tensor:
        return _ops.div(self, other)

    def pow(self, other: Any) -> Tensor:
        return _ops.pow(self, other)

    def neg(self) -> Tensor:
        return _ops.neg(self)

    def abs(self) -> Tensor:
        return _ops.abs(self)

    def exp(self) -> Tensor:
        return _ops.exp(self)

    def expm1(self) -> Tensor:
        return _ops.expm1(self)

    def log(self) -> Tensor:
        return _ops.log(self)

    def log1p(self) -> Tensor:
        return _ops.log1p(self)

    def log2(self) -> Tensor:
        return _ops.log2(self)

    def log10(self) -> Tensor:
        return _ops.log10(self)

    def sqrt(self) -> Tensor:
        return _ops.sqrt(self)

    def rsqrt(self) -> Tensor:
        return _ops.rsqrt(self)

    def square(self) -> Tensor:
        return _ops.square(self)

    def reciprocal(self) -> Tensor:
        return _ops.reciprocal(self)

    def sin(self) -> Tensor:
        return _ops.sin(self)

    def cos(self) -> Tensor:
        return _ops.cos(self)

    def tan(self) -> Tensor:
        return _ops.tan(self)

    def tanh(self) -> Tensor:
        return _ops.tanh(self)

    def sigmoid(self) -> Tensor:
        return _ops.sigmoid(self)

    def relu(self) -> Tensor:
        return _ops.relu(self)

    def sign(self) -> Tensor:
        return _ops.sign(self)

    def floor(self) -> Tensor:
        return _ops.floor(self)

    def ceil(self) -> Tensor:
        return _ops.ceil(self)

    def round(self) -> Tensor:
        return _ops.round(self)

    def clamp(self, min: Any = None, max: Any = None) -> Tensor:
        return _ops.clamp(self, min, max)

    clip = clamp

    def maximum(self, other: Any) -> Tensor:
        return _ops.maximum(self, other)

    def minimum(self, other: Any) -> Tensor:
        return _ops.minimum(self, other)

    def masked_fill(self, mask: Any, value: Any) -> Tensor:
        return _ops.masked_fill(self, mask, value)

    def isnan(self) -> Tensor:
        return _ops.isnan(self)

    def isfinite(self) -> Tensor:
        return _ops.isfinite(self)

    # -- reductions -----------------------------------------------------------------------
    def sum(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.sum(self, dim, keepdim)

    def mean(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.mean(self, dim, keepdim)

    def prod(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.prod(self, dim, keepdim)

    def var(self, dim: Any = None, keepdim: _bool = False, correction: _int = 1) -> Tensor:
        return _ops.var(self, dim, keepdim, correction)

    def std(self, dim: Any = None, keepdim: _bool = False, correction: _int = 1) -> Tensor:
        return _ops.std(self, dim, keepdim, correction)

    def amax(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.amax(self, dim, keepdim)

    def amin(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.amin(self, dim, keepdim)

    def max(self, dim: _int | None = None, keepdim: _bool = False) -> Any:
        return _ops.max(self, dim, keepdim)

    def min(self, dim: _int | None = None, keepdim: _bool = False) -> Any:
        return _ops.min(self, dim, keepdim)

    def argmax(self, dim: _int | None = None, keepdim: _bool = False) -> Tensor:
        return _ops.argmax(self, dim, keepdim)

    def argmin(self, dim: _int | None = None, keepdim: _bool = False) -> Tensor:
        return _ops.argmin(self, dim, keepdim)

    def logsumexp(self, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.logsumexp(self, dim, keepdim)

    def norm(self, p: Any = 2, dim: Any = None, keepdim: _bool = False) -> Tensor:
        return _ops.norm(self, p, dim, keepdim)

    def cumsum(self, dim: _int) -> Tensor:
        return _ops.cumsum(self, dim)

    def cumprod(self, dim: _int) -> Tensor:
        return _ops.cumprod(self, dim)

    def softmax(self, dim: _int = -1) -> Tensor:
        return _ops.softmax(self, dim)

    def log_softmax(self, dim: _int = -1) -> Tensor:
        return _ops.log_softmax(self, dim)

    def all(self, dim: Any = None) -> Tensor:
        return _ops.all(self, dim)

    def any(self, dim: Any = None) -> Tensor:
        return _ops.any(self, dim)

    # -- shape methods ----------------------------------------------------------------------
    def reshape(self, *shape: Any) -> Tensor:
        return _ops.reshape(self, _shape_arg(shape))

    def view(self, *shape: Any) -> Tensor:
        return _ops.view(self, _shape_arg(shape))

    def view_as(self, other: Tensor) -> Tensor:
        return _ops.view(self, other.shape)

    def reshape_as(self, other: Tensor) -> Tensor:
        return _ops.reshape(self, other.shape)

    def flatten(self, start_dim: _int = 0, end_dim: _int = -1) -> Tensor:
        return _ops.flatten(self, start_dim, end_dim)

    def unflatten(self, dim: _int, sizes: Sequence[_int]) -> Tensor:
        return _ops.unflatten(self, dim, sizes)

    def permute(self, *dims: Any) -> Tensor:
        return _ops.permute(self, _shape_arg(dims))

    def transpose(self, dim0: _int, dim1: _int) -> Tensor:
        return _ops.transpose(self, dim0, dim1)

    def swapaxes(self, dim0: _int, dim1: _int) -> Tensor:
        return _ops.transpose(self, dim0, dim1)

    def movedim(self, source: Any, destination: Any) -> Tensor:
        return _ops.movedim(self, source, destination)

    @property
    def T(self) -> Tensor:
        return _ops.permute(self, tuple(range(self.ndim - 1, -1, -1)))

    @property
    def mT(self) -> Tensor:
        return _ops.transpose(self, -2, -1)

    def t(self) -> Tensor:
        if self.ndim > 2:
            raise ValueError("t() expects a tensor with at most 2 dimensions")
        return self.T

    def expand(self, *shape: Any) -> Tensor:
        return _ops.expand(self, _shape_arg(shape))

    def expand_as(self, other: Tensor) -> Tensor:
        return _ops.expand(self, other.shape)

    def broadcast_to(self, shape: Sequence[_int]) -> Tensor:
        return _ops.expand(self, tuple(shape))

    def squeeze(self, dim: Any = None) -> Tensor:
        return _ops.squeeze(self, dim)

    def unsqueeze(self, dim: _int) -> Tensor:
        return _ops.unsqueeze(self, dim)

    def flip(self, dims: Any) -> Tensor:
        return _ops.flip(self, dims)

    def roll(self, shifts: Any, dims: Any = None) -> Tensor:
        return _ops.roll(self, shifts, dims)

    def repeat(self, *reps: Any) -> Tensor:
        return _ops.repeat(self, _shape_arg(reps))

    def split(self, split_size: Any, dim: _int = 0) -> list[Tensor]:
        return _ops.split(self, split_size, dim)

    def chunk(self, chunks: _int, dim: _int = 0) -> list[Tensor]:
        return _ops.chunk(self, chunks, dim)

    def unbind(self, dim: _int = 0) -> list[Tensor]:
        return _ops.unbind(self, dim)

    def narrow(self, dim: _int, start: _int, length: _int) -> Tensor:
        return _ops.narrow(self, dim, start, length)

    def tril(self, diagonal: _int = 0) -> Tensor:
        return _ops.tril(self, diagonal)

    def triu(self, diagonal: _int = 0) -> Tensor:
        return _ops.triu(self, diagonal)

    def diagonal(self, offset: _int = 0, dim1: _int = 0, dim2: _int = 1) -> Tensor:
        return _ops.diagonal(self, offset, dim1, dim2)

    # -- indexing helpers ---------------------------------------------------------------------
    def gather(self, dim: _int, index: Any) -> Tensor:
        return _ops.gather(self, dim, index)

    def scatter(self, dim: _int, index: Any, src: Any) -> Tensor:
        return _ops.scatter(self, dim, index, src)

    def scatter_add(self, dim: _int, index: Any, src: Any) -> Tensor:
        return _ops.scatter_add(self, dim, index, src)

    def index_select(self, dim: _int, index: Any) -> Tensor:
        return _ops.index_select(self, dim, index)

    def sort(self, dim: _int = -1, descending: _bool = False) -> tuple[Tensor, Tensor]:
        return _ops.sort(self, dim, descending)

    def argsort(self, dim: _int = -1, descending: _bool = False) -> Tensor:
        return _ops.argsort(self, dim, descending)

    def topk(
        self, k: _int, dim: _int = -1, largest: _bool = True, sorted: _bool = True
    ) -> tuple[Tensor, Tensor]:
        return _ops.topk(self, k, dim, largest, sorted)

    # -- linear algebra ---------------------------------------------------------------------
    def matmul(self, other: Any) -> Tensor:
        return _ops.matmul(self, other)

    def dot(self, other: Any) -> Tensor:
        return _ops.dot(self, other)


def _rebuild(cls: type[Tensor], data: Array, requires_grad: bool) -> Tensor:
    out = cls.__new__(cls)
    out._init(np.array(data, copy=True))
    out._requires_grad = requires_grad
    return out


def _shape_arg(args: tuple[Any, ...]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], tuple | list):
        return tuple(int(a) for a in args[0])
    return tuple(int(a) for a in args)


def _as_tensor_like(x: Any, like: Tensor) -> Tensor:
    if isinstance(x, Tensor):
        return x
    return Tensor._wrap(np.asarray(x, dtype=like._data.dtype))


from spindle import ops as _ops  # noqa: E402
