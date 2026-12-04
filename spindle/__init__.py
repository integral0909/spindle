"""spindle: tensors with automatic differentiation, built on numpy."""

from spindle import autograd, compiler, func, nn, ops, optim, random, testing, utils
from spindle._dtype import (
    DType,
    bool_,
    float32,
    float64,
    get_default_dtype,
    int8,
    int16,
    int32,
    int64,
    set_default_dtype,
    uint8,
)
from spindle._tensor import Tensor
from spindle.autograd import (
    enable_grad,
    forward_ad,
    grad,
    is_grad_enabled,
    no_grad,
    set_grad_enabled,
)
from spindle.autograd.function import Function
from spindle.compiler import compile
from spindle.creation import (
    arange,
    as_tensor,
    empty,
    eye,
    from_numpy,
    full,
    full_like,
    linspace,
    ones,
    ones_like,
    tensor,
    zeros,
    zeros_like,
)
from spindle.ops import *  # noqa: F403
from spindle.random import (
    Generator,
    manual_seed,
    rand,
    rand_like,
    randint,
    randn,
    randn_like,
    randperm,
)
from spindle.serialization import load, save

bool = bool_  # noqa: A001
float = float32  # noqa: A001
double = float64
long = int64
int = int64  # noqa: A001

__version__ = "0.1.0"

__all__ = [
    "DType",
    "Function",
    "Generator",
    "Tensor",
    "arange",
    "as_tensor",
    "autograd",
    "optim",
    "load",
    "save",
    "compile",
    "compiler",
    "bool",
    "bool_",
    "double",
    "empty",
    "enable_grad",
    "eye",
    "float",
    "float32",
    "float64",
    "forward_ad",
    "from_numpy",
    "func",
    "nn",
    "testing",
    "utils",
    "full",
    "full_like",
    "get_default_dtype",
    "grad",
    "int",
    "int8",
    "int16",
    "int32",
    "int64",
    "is_grad_enabled",
    "linspace",
    "long",
    "manual_seed",
    "no_grad",
    "ones",
    "ones_like",
    "ops",
    "rand",
    "rand_like",
    "randint",
    "randn",
    "randn_like",
    "randperm",
    "random",
    "set_default_dtype",
    "set_grad_enabled",
    "tensor",
    "uint8",
    "zeros",
    "zeros_like",
]
__all__ += ops.__all__
