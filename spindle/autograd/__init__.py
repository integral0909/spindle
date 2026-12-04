"""Automatic differentiation: graph nodes, the engine and grad mode switches."""

from spindle.autograd import forward_ad
from spindle.autograd.engine import backward, grad
from spindle.autograd.function import Context, Function, Node
from spindle.autograd.grad_mode import enable_grad, is_grad_enabled, no_grad, set_grad_enabled

__all__ = [
    "Context",
    "Function",
    "Node",
    "backward",
    "enable_grad",
    "forward_ad",
    "grad",
    "is_grad_enabled",
    "no_grad",
    "set_grad_enabled",
]
