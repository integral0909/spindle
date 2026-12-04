"""Multi-head attention and a Transformer encoder."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from spindle._tensor import Tensor
from spindle.nn import functional as F
from spindle.nn import init
from spindle.nn.layers import Dropout, LayerNorm, Linear, _empty
from spindle.nn.module import Module, ModuleList
from spindle.ops import elementwise as E
from spindle.ops import reduction as R
from spindle.ops import shape as S
from spindle.ops.linalg import matmul


class MultiheadAttention(Module):
    """Multi-head scaled dot-product attention.

    Masks follow the common convention: in a bool ``attn_mask`` or
    ``key_padding_mask``, True marks positions that may NOT be attended to.
    A float ``attn_mask`` is added to the attention scores.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout, self.batch_first = dropout, batch_first
        self.in_proj_weight = _empty(3 * embed_dim, embed_dim, dtype=dtype)
        self.in_proj_bias = _empty(3 * embed_dim, dtype=dtype) if bias else None
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias, dtype=dtype)
        init.xavier_uniform_(self.in_proj_weight)
        if self.out_proj.bias is not None:
            init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        if not self.batch_first:
            query, key, value = (S.transpose(t, 0, 1) for t in (query, key, value))
        n, lq, e = query.shape
        lk = key.shape[1]
        h, d = self.num_heads, self.head_dim
        w = self.in_proj_weight
        b = self.in_proj_bias
        wq, wk, wv = S.chunk(w, 3, 0)
        bq, bk, bv = S.chunk(b, 3, 0) if b is not None else (None, None, None)
        q = F.linear(query, wq, bq)
        k = F.linear(key, wk, bk)
        v = F.linear(value, wv, bv)

        def heads(t: Tensor, length: int) -> Tensor:
            return S.transpose(S.reshape(t, (n, length, h, d)), 1, 2)

        q, k, v = heads(q, lq), heads(k, lk), heads(v, lk)
        scores = matmul(q, S.transpose(k, -2, -1)) * (1.0 / math.sqrt(d))
        blocked = np.zeros((n, 1, lq, lk), dtype=bool)
        blocked_t: Tensor | None = None
        if is_causal:
            blocked |= ~np.tril(np.ones((lq, lk), dtype=bool))
        if attn_mask is not None:
            if attn_mask.dtype.is_floating:
                m = attn_mask
                if m.ndim == 3:
                    m = S.reshape(m, (n, h, lq, lk))
                scores = scores + m
            else:
                am = attn_mask if attn_mask.ndim == 2 else S.reshape(attn_mask, (n, h, lq, lk))
                blocked_t = am if blocked_t is None else (blocked_t | am)
        if key_padding_mask is not None:
            kp = S.reshape(key_padding_mask, (n, 1, 1, lk))
            blocked_t = kp if blocked_t is None else (blocked_t | kp)
        if blocked.any():
            scores = E.where(Tensor._wrap(blocked), -math.inf, scores)
        if blocked_t is not None:
            scores = E.where(blocked_t, -math.inf, scores)
        attn = F.softmax(scores, -1)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, self.dropout, True)
        out = matmul(attn, v)
        out = S.reshape(S.transpose(out, 1, 2), (n, lq, e))
        out = self.out_proj(out)
        if not self.batch_first:
            out = S.transpose(out, 0, 1)
        weights = None
        if need_weights:
            weights = R.mean(attn, 1) if average_attn_weights else attn
        return out, weights


class TransformerEncoderLayer(Module):
    """Self-attention followed by a feed-forward block, each with a residual.

    ``norm_first=True`` gives the pre-norm variant.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, dtype=dtype
        )
        self.linear1 = Linear(d_model, dim_feedforward, dtype=dtype)
        self.linear2 = Linear(dim_feedforward, d_model, dtype=dtype)
        self.dropout = Dropout(dropout)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, dtype=dtype)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, dtype=dtype)
        if activation not in ("relu", "gelu"):
            raise ValueError("activation must be 'relu' or 'gelu'")
        self.activation = activation
        self.norm_first = norm_first

    def _act(self, x: Tensor) -> Tensor:
        return F.relu(x) if self.activation == "relu" else F.gelu(x)

    def _sa(self, x: Tensor, mask: Tensor | None, pad: Tensor | None, is_causal: bool) -> Tensor:
        out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=pad,
            attn_mask=mask,
            need_weights=False,
            is_causal=is_causal,
        )
        return self.dropout1(out)  # type: ignore[no-any-return]

    def _ff(self, x: Tensor) -> Tensor:
        return self.dropout2(self.linear2(self.dropout(self._act(self.linear1(x)))))  # type: ignore[no-any-return]

    def forward(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff(self.norm2(x))
        else:
            x = self.norm1(x + self._sa(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff(x))
        return x


class TransformerEncoder(Module):
    """A stack of copies of ``encoder_layer``."""

    def __init__(
        self, encoder_layer: TransformerEncoderLayer, num_layers: int, norm: Module | None = None
    ) -> None:
        super().__init__()
        self.layers = ModuleList(copy.deepcopy(encoder_layer) for _ in range(num_layers))
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        for layer in self.layers:
            x = layer(x, mask, src_key_padding_mask, is_causal)
        if self.norm is not None:
            x = self.norm(x)
        return x
