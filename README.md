# spindle

spindle is a tensor library with automatic differentiation for Python. It
stores data in numpy arrays and uses numpy for the arithmetic. On top of that
it adds:

- a `Tensor` type with dtypes, broadcasting, views and in-place operations
  that are checked for autograd hazards,
- reverse-mode autodiff on a dynamic tape, with gradients of gradients,
- forward-mode autodiff with dual numbers,
- function transforms (`grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`,
  a loop-based `vmap`), custom autograd functions, gradient checkpointing and
  hooks,
- a tracer and a small compiler (dead code elimination, constant folding,
  common subexpression elimination, fusion of elementwise chains, memory
  planning),
- a neural network package: modules, layers, losses, optimizers, learning
  rate schedules, a data loader and a file format for weights.

The only runtime dependency is numpy (2.0 or newer). Python 3.10 or newer.

## Quick start

```bash
git clone <this repository> spindle
cd spindle
python -m venv .venv
. .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements-dev.txt   # pytest, ruff, mypy (for development)
python -m pytest -q
```

```python
import spindle as sp

x = sp.tensor([0.5, -1.0, 2.0], requires_grad=True)
y = (sp.tanh(x) * x**2).sum()
y.backward()
print(x.grad)

# Second derivatives: forward-over-reverse Hessian
f = lambda t: (sp.sin(t) * t).sum()
print(sp.func.hessian(f)(sp.tensor([1.0, 2.0], dtype=sp.float64)))

# Forward mode
_, tangent = sp.func.jvp(sp.exp, (sp.tensor([0.0, 1.0]),), (sp.tensor([1.0, 1.0]),))
print(tangent)


# Trace, optimise and replay a function
@sp.compile
def layer(a, w):
    return sp.gelu(a @ w) * 0.5 + 1.0


a, w = sp.randn(4, 3), sp.randn(3, 2)
print(layer.graph(a, w).pretty())
```

Output:

```
tensor([0.6587, 1.9432, 4.1387])
tensor([[ 0.2391,  0.    ],
        [-0.    , -2.6509]], dtype=spindle.float64)
tensor([1.    , 2.7183])
%0 = input[0] : float32[4, 3]
%1 = input[1] : float32[3, 2]
%2 = Matmul(%0, %1) : float32[4, 2]
%5 = Fused[Gelu,Mul,Add](%2) : float32[4, 2]
return %5
```

A training loop looks like it does in other array frameworks:

```python
import spindle as sp
import spindle.nn as nn
import spindle.nn.functional as F

sp.manual_seed(0)
x = sp.randn(256, 4)
y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()  # three classes
data = sp.utils.TensorDataset(x, y)

model = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 3))
opt = sp.optim.AdamW(model.parameters(), lr=1e-2)
for epoch in range(20):
    for xb, yb in sp.utils.DataLoader(data, batch_size=32, shuffle=True, seed=0):
        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
sp.save(model.state_dict(), "model.spdl")
model.load_state_dict(sp.load("model.spdl"))
```

## Examples

All three run in CI with reduced sizes.

| script | what it does | result on the test machine (default settings) |
|---|---|---|
| `examples/char_transformer.py` | 2-layer causal Transformer, 63k parameters, next-character prediction on four public domain sonnets (`examples/data/sonnets.txt`); saves, reloads and samples | mean loss of the last 20 steps 2.03 after the default 600 steps, 1.80 with `--steps 800` (uniform baseline 3.97); samples have the line layout and letter patterns of the poems but are mostly not real words |
| `examples/shapes_cnn.py` | CNN with batch norm on generated 16x16 circles, squares and triangles | test accuracy 0.957 on 300 held-out images after the default 8 epochs |
| `examples/pinn_poisson.py` | physics-informed MLP for u'' = -π² sin(πx), u(0) = u(1) = 0, using second derivatives with respect to the input; Adam then L-BFGS | max error 4.7e-6 against sin(πx) |

Each prints its loss curve as numbers and as a one-line text plot.

## Op coverage

There are 99 primitive differentiable ops (subclasses of `Function`). The
public API has more, because ops such as `var`, `layer_norm`, `conv2d` or
`cross_entropy` are built from the primitives. Every entry below has
gradient checks (first order, second order and forward mode), except where
noted under "Status".

| group | ops |
|---|---|
| arithmetic | add, sub, mul, div, pow, neg, abs, reciprocal, square, sqrt, rsqrt, remainder, maximum, minimum, clamp, where, hypot, atan2, logaddexp |
| exp / log | exp, exp2, expm1, log, log2, log10, log1p, logsigmoid, softplus |
| trigonometric | sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh |
| activations | relu, relu6, leaky_relu, elu, selu, gelu (exact and tanh), silu, mish, sigmoid, hardtanh, hardsigmoid, hardswish, softsign, erf, erfc |
| piecewise constant (zero gradient) | sign, floor, ceil, round, trunc |
| reductions | sum, mean, prod, amax, amin, max/min along a dim, var, std, logsumexp, norm (1, 2, inf, p), cumsum, cumprod |
| shape | reshape, view, flatten, unflatten, permute, transpose, movedim, expand, squeeze, unsqueeze, cat, stack, split, chunk, unbind, narrow, flip, roll, pad, repeat, repeat_interleave, tril, triu, diagonal, diag_embed, broadcast_tensors |
| indexing | basic and advanced `__getitem__` (gradients scatter-add for repeated indices), `__setitem__`, index_set, index_add, gather, scatter, scatter_add, index_select, masked_fill, sort, topk |
| linear algebra | matmul (with batch broadcasting and 1-D rules), einsum (with `...`), outer, dot, tensordot, trace, inv, det, solve, cholesky |
| neural network | softmax, log_softmax, conv1d, conv2d (stride, padding incl. "same", dilation, groups), unfold, max_pool1d/2d, avg_pool1d/2d, adaptive_avg_pool2d, layer_norm, batch_norm, group_norm, dropout, embedding, scaled dot-product attention |
| losses | cross_entropy (class indices or probabilities, label smoothing, class weights, ignore_index), nll_loss, mse, l1, huber, smooth_l1, binary_cross_entropy, binary_cross_entropy_with_logits (pos_weight), kl_div |
| other | cast between float dtypes, clone, in-place ops on tensors and views, checkpoint |

Layers in `spindle.nn`: Linear, Conv1d, Conv2d, MaxPool1d/2d, AvgPool2d,
AdaptiveAvgPool2d, Embedding, LayerNorm, BatchNorm1d/2d, GroupNorm, Dropout,
LSTM, GRU (multi-layer, bidirectional), LSTMCell, GRUCell,
MultiheadAttention, TransformerEncoderLayer (pre- and post-norm),
TransformerEncoder, activation modules and loss modules.

Optimizers in `spindle.optim`: SGD (momentum, dampening, Nesterov), Adam
(AMSGrad), AdamW, RMSprop (momentum, centered), Adagrad, LBFGS (optional
backtracking line search). Schedules: LambdaLR, StepLR, MultiStepLR,
ExponentialLR, CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR,
ReduceLROnPlateau.

## Architecture

```
                 user code
                     |
    +----------------+-----------------+
    |                                  |
 spindle.nn  (Module, layers,       spindle.func   (grad, vjp, jvp,
   losses)   spindle.optim           jacrev, jacfwd, hessian, vmap)
    |        spindle.utils.data        |
    +----------------+-----------------+
                     |
               Tensor methods
                     |
             spindle.ops.*  (functional ops; composite ops are built here)
                     |
          Function.apply  ------------------->  compiler tracer (when active)
          |      |      \                              |
     forward  graph Node  tangent (forward AD)     Graph IR -> passes
     (numpy)     |                                     -> generated Python
                 v                                        function over numpy
          autograd engine  (backward runs Function.backward,
                            which is itself made of ops)
```

| module | contents |
|---|---|
| `spindle/_tensor.py` | `Tensor`: storage, dtype, views, version counter, in-place machinery, methods |
| `spindle/_dtype.py` | dtypes and the default float dtype |
| `spindle/autograd/function.py` | `Function`, `Context` (saved tensors with version checks), `Node`, `AccumulateGrad` |
| `spindle/autograd/engine.py` | reverse-mode engine, `backward`, `grad` |
| `spindle/autograd/forward_ad.py` | dual levels, `make_dual`, `unpack_dual` |
| `spindle/autograd/grad_mode.py` | `no_grad`, `enable_grad`, `set_grad_enabled` |
| `spindle/ops/` | elementwise, reduction, shape, indexing, linalg and nn primitives plus their functional wrappers |
| `spindle/func.py` | function transforms |
| `spindle/compiler/` | tracer, IR, passes, code generation, `spindle.compile` |
| `spindle/nn/` | `Module`, `Parameter`, layers, RNNs, attention, losses, init, clipping |
| `spindle/optim/` | optimizers and learning rate schedules |
| `spindle/utils/` | `DataLoader`, datasets, `checkpoint` |
| `spindle/serialization.py` | `save` / `load` (JSON header + aligned raw arrays) |
| `spindle/testing.py` | `gradcheck`, `gradgradcheck`, `jvpcheck` |
| `spindle/random.py` | seeded generators |

[docs/internals.md](docs/internals.md) explains each part in more detail.

## How correctness is checked

- **Gradient checks from an op database.** `tests/op_db.py` holds sample
  inputs for 163 op variants (primitives, composite ops, the functional forms
  of layers, and losses): different shapes, broadcasting pairs, scalars,
  negative strides, repeated indices, groups and dilation for convolutions.
  `tests/test_gradcheck_ops.py` turns each sample into a first-order check, a
  second-order check and a forward-mode check (checkpointing: first order
  only), all in float64 against central finite differences.
- **Coverage.** `tests/test_op_coverage.py` records which `Function` classes
  run while the samples are evaluated and differentiated twice, and fails if
  any differentiable class in the package was not exercised.
- **Property tests** with seeded generators: broadcasting against numpy,
  random expression trees (values, gradients, forward mode), linearity of
  the gradient, jvp against the reverse-mode Jacobian, index gradient counts,
  in-place against out-of-place programs, softmax identities.
- **Reference implementations.** Convolution against a naive loop, LSTM and
  GRU against numpy loops, multi-head attention against a numpy version,
  batch norm statistics, losses against their formulas.
- **Compiler.** Compiled functions are compared with eager runs, with each
  pass on and off, including a training step that computes gradients inside
  the compiled function.
- **Optimizers** are checked against values worked out by hand (for example
  SGD with Nesterov momentum on f(p) = p²).
- **Numerical stability**: softmax, log-softmax, logsumexp, sigmoid, BCE with
  logits and cross entropy with inputs around ±1e4 to ±1e6, all-`-inf`
  inputs, and erf against `math.erf`.

There are 1844 tests. They run in about 15 to 40 seconds on the test machine
depending on load.

## Performance

spindle runs every op as a numpy call plus Python bookkeeping, so it is
slower than numpy for small tensors and close to numpy for large ones. The
compiler removes most of the bookkeeping by replaying a traced graph as one
generated Python function.

Measured with `python benchmarks/bench_compile.py` on an Apple arm64 machine (macOS),
Python 3.14.3, numpy 2.3.5. Times are process CPU time per call, median of 7
repeats; the table shows the median of three runs of the script. The machine
was busy with other work during the runs and repeated runs differed by up to
about 30 % for the MLP rows, so small differences in those rows are noise.

| case | numpy | spindle eager | compiled | compiled + fusion |
|---|---|---|---|---|
| elementwise chain (12 ops), 1,000 floats | 27 µs | 145 µs | 30 µs | 31 µs |
| elementwise chain (12 ops), 1,000,000 floats | 20.0 ms | 19.0 ms | 20.5 ms | 17.0 ms |
| MLP forward, 784-256-256-10, batch 64 | 353 µs | 404 µs | 482 µs | 411 µs |
| MLP loss + gradients, same model | 1.01 ms | 2.06 ms | 1.20 ms | 1.18 ms |
| Transformer encoder layer forward, 8x32x64 | - | 2.71 ms | 1.71 ms | 1.45 ms |

"numpy" is the same computation written by hand in numpy (for the gradient
row, a hand-written backward pass). "compiled" runs the traced graph after
dead code elimination, folding and CSE; "+ fusion" also fuses elementwise
chains and reuses buffers, which is the default.

What this shows:

- For small tensors the eager overhead is about 10 µs per op. Compiling
  removes nearly all of it.
- For large elementwise chains, fusion writes intermediate results into one
  buffer instead of allocating a new array per op. That gave about 15 % over
  plain numpy here. numpy still makes one pass over memory per op; spindle
  does not generate native loops.
- When matrix products dominate (the MLP rows), all variants are within
  noise of each other except eager training, which pays for building the
  graph.

## Status

Working and tested: everything listed above. Known gaps:

- CPU only. No GPU, no multithreading beyond what numpy's BLAS does.
- `vmap` is a Python loop plus `stack`.
- The compiler traces with real data, so data-dependent control flow is
  frozen at trace time and random numbers drawn inside a compiled function
  are constants. In-place writes to views are rejected while tracing.
  Compiled outputs carry no autograd history (compute gradients inside the
  function instead).
- Gradient checkpointing supports first-order gradients only, and when used
  with `spindle.grad` it also accumulates into the `.grad` of parameters used
  inside the checkpointed function.
- `prod` and `cumprod` gradients divide by the input, so inputs that contain
  zeros give `nan` gradients.
- `einsum` cannot differentiate an operand with a repeated index (such as
  `"ii->i"`); use `diagonal` instead.
- `amax`/`amin` split the gradient evenly between tied maxima; `max(dim)`
  sends it to the first one.
- There is no complex dtype and no float16.
- `embedding(..., padding_idx=i)` blocks the gradient of row `i` on purpose,
  so that variant is tested directly instead of with finite differences.
- CTC loss is not implemented.

## Roadmap

1. A GPU backend behind the same `Function` interface (the ops only need an
   array module with numpy's API for most of their forward passes).
2. ONNX export from the compiler's graph IR.
3. Distributed data parallel training (gradient all-reduce between
   processes).
4. Quantization: int8 weights and activations with calibration.
5. Sparse tensors (COO) with sparse-dense matmul and its gradient.

## License

MIT. See [LICENSE](LICENSE).
