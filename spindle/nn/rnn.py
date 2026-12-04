"""Recurrent layers: LSTM and GRU (single cells and multi-layer stacks)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spindle import _dtype
from spindle._tensor import Tensor
from spindle.nn import functional as F
from spindle.nn import init
from spindle.nn.module import Module
from spindle.nn.parameter import Parameter
from spindle.ops import elementwise as E
from spindle.ops import shape as S


def _param(*shape: int, dtype: Any) -> Parameter:
    d = (_dtype.resolve(dtype) or _dtype.get_default_dtype()).np_dtype
    return Parameter(np.zeros(shape, dtype=d))


class LSTMCell(Module):
    """One LSTM step. Gate order in the weights: input, forget, cell, output."""

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True, dtype: Any = None):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.weight_ih = _param(4 * hidden_size, input_size, dtype=dtype)
        self.weight_hh = _param(4 * hidden_size, hidden_size, dtype=dtype)
        self.bias_ih = _param(4 * hidden_size, dtype=dtype) if bias else None
        self.bias_hh = _param(4 * hidden_size, dtype=dtype) if bias else None
        bound = 1.0 / math.sqrt(hidden_size)
        for p in self.parameters():
            init.uniform_(p, -bound, bound)

    def forward(
        self, x: Tensor, state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        if state is None:
            z = Tensor._wrap(np.zeros((x.shape[0], self.hidden_size), dtype=x._data.dtype))
            state = (z, z)
        h, c = state
        return lstm_step(x, h, c, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)


def lstm_step(
    x: Tensor,
    h: Tensor,
    c: Tensor,
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor | None,
    b_hh: Tensor | None,
) -> tuple[Tensor, Tensor]:
    gates = F.linear(x, w_ih, b_ih) + F.linear(h, w_hh, b_hh)
    i, f, g, o = S.chunk(gates, 4, -1)
    i, f, o = E.sigmoid(i), E.sigmoid(f), E.sigmoid(o)
    g = E.tanh(g)
    c2 = f * c + i * g
    h2 = o * E.tanh(c2)
    return h2, c2


class GRUCell(Module):
    """One GRU step. Gate order in the weights: reset, update, new."""

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True, dtype: Any = None):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.weight_ih = _param(3 * hidden_size, input_size, dtype=dtype)
        self.weight_hh = _param(3 * hidden_size, hidden_size, dtype=dtype)
        self.bias_ih = _param(3 * hidden_size, dtype=dtype) if bias else None
        self.bias_hh = _param(3 * hidden_size, dtype=dtype) if bias else None
        bound = 1.0 / math.sqrt(hidden_size)
        for p in self.parameters():
            init.uniform_(p, -bound, bound)

    def forward(self, x: Tensor, h: Tensor | None = None) -> Tensor:
        if h is None:
            h = Tensor._wrap(np.zeros((x.shape[0], self.hidden_size), dtype=x._data.dtype))
        return gru_step(x, h, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)


def gru_step(
    x: Tensor,
    h: Tensor,
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor | None,
    b_hh: Tensor | None,
) -> Tensor:
    gi = F.linear(x, w_ih, b_ih)
    gh = F.linear(h, w_hh, b_hh)
    ir, iz, inn = S.chunk(gi, 3, -1)
    hr, hz, hn = S.chunk(gh, 3, -1)
    r = E.sigmoid(ir + hr)
    z = E.sigmoid(iz + hz)
    n = E.tanh(inn + r * hn)
    return (1.0 - z) * n + z * h


class _RNNBase(Module):
    gates = 4
    mode = "lstm"

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.batch_first, self.dropout, self.bidirectional = batch_first, dropout, bidirectional
        self.bias = bias
        dirs = 2 if bidirectional else 1
        g = self.gates * hidden_size
        bound = 1.0 / math.sqrt(hidden_size)
        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size * dirs
            for d in range(dirs):
                sfx = f"_l{layer}" + ("_reverse" if d == 1 else "")
                setattr(self, "weight_ih" + sfx, _param(g, in_size, dtype=dtype))
                setattr(self, "weight_hh" + sfx, _param(g, hidden_size, dtype=dtype))
                if bias:
                    setattr(self, "bias_ih" + sfx, _param(g, dtype=dtype))
                    setattr(self, "bias_hh" + sfx, _param(g, dtype=dtype))
        for p in self.parameters():
            init.uniform_(p, -bound, bound)

    def _weights(self, layer: int, d: int) -> tuple[Any, Any, Any, Any]:
        sfx = f"_l{layer}" + ("_reverse" if d == 1 else "")
        return (
            getattr(self, "weight_ih" + sfx),
            getattr(self, "weight_hh" + sfx),
            getattr(self, "bias_ih" + sfx) if self.bias else None,
            getattr(self, "bias_hh" + sfx) if self.bias else None,
        )

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        if self.batch_first:
            x = S.transpose(x, 0, 1)
        seq, batch = x.shape[0], x.shape[1]
        dirs = 2 if self.bidirectional else 1
        zeros = Tensor._wrap(
            np.zeros((self.num_layers * dirs, batch, self.hidden_size), dtype=x._data.dtype)
        )
        if self.mode == "lstm":
            h0, c0 = state if state is not None else (zeros, zeros)
        else:
            h0 = state if state is not None else zeros
            c0 = zeros
        layer_in = x
        h_out: list[Tensor] = []
        c_out: list[Tensor] = []
        for layer in range(self.num_layers):
            outs_dir = []
            for d in range(dirs):
                w_ih, w_hh, b_ih, b_hh = self._weights(layer, d)
                h = h0[layer * dirs + d]
                c = c0[layer * dirs + d]
                steps = range(seq - 1, -1, -1) if d == 1 else range(seq)
                outs: list[Tensor] = [h] * seq
                for t in steps:
                    if self.mode == "lstm":
                        h, c = lstm_step(layer_in[t], h, c, w_ih, w_hh, b_ih, b_hh)
                    else:
                        h = gru_step(layer_in[t], h, w_ih, w_hh, b_ih, b_hh)
                    outs[t] = h
                outs_dir.append(S.stack(outs, 0))
                h_out.append(h)
                c_out.append(c)
            layer_in = outs_dir[0] if dirs == 1 else S.cat(outs_dir, -1)
            if self.dropout > 0 and self.training and layer < self.num_layers - 1:
                layer_in = F.dropout(layer_in, self.dropout, True)
        output = S.transpose(layer_in, 0, 1) if self.batch_first else layer_in
        h_n = S.stack(h_out, 0)
        if self.mode == "lstm":
            return output, (h_n, S.stack(c_out, 0))
        return output, h_n

    def extra_repr(self) -> str:
        return f"{self.input_size}, {self.hidden_size}, num_layers={self.num_layers}"


class LSTM(_RNNBase):
    """Multi-layer LSTM. Input is (seq, batch, features) unless ``batch_first``.

    Returns ``(output, (h_n, c_n))``.
    """

    gates = 4
    mode = "lstm"


class GRU(_RNNBase):
    """Multi-layer GRU. Returns ``(output, h_n)``."""

    gates = 3
    mode = "gru"
