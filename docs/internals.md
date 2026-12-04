# How spindle works inside

This note explains the main moving parts in plain words. It follows the code
layout, so you can read it next to the source.

## Tensors

A `Tensor` (`spindle/_tensor.py`) wraps a numpy array. Next to the array it
keeps:

- `grad_fn`: the graph node that produced it, or `None` for a leaf.
- `requires_grad` and `grad`.
- `_version`: a small counter object. In-place writes increase it. Views and
  detached copies share the same counter object with the tensor they came
  from, so a write through any alias is seen by all of them.
- `_base` and `_view_fn` for views: the tensor whose memory the view points
  into, and a function that rebuilds the view from that base.
- `_tangents`: forward-mode tangents, keyed by dual level.

numpy does the actual storage, broadcasting and kernels. A view in spindle is
a numpy view; spindle only records how it was made.

## Ops are Function classes

Every differentiable operation is a subclass of `Function`
(`spindle/autograd/function.py`). It has:

- `forward(ctx, *arrays, **attrs)`: plain numpy in, numpy out.
- `backward(ctx, grad)`: works on tensors and returns one gradient per
  positional input. Because it is written with tensor ops, running it while
  recording gives a graph for the gradient itself. That is how second and
  higher derivatives work: there is no separate code path.
- `jvp(ctx, out, *tangents)` (optional): the forward-mode rule.

`Function.apply` does the bookkeeping. It decides whether a graph node is
needed (grad mode is on and some input requires grad), calls `forward`,
wraps the result, creates the `Node`, records view information, computes the
tangent if forward mode is active, and tells the tracer (if one is running)
about the call.

Ops save what their backward needs with `ctx.save_inputs(...)` and
`ctx.save_output()`. Saving records the version of each saved tensor. When
backward reads them back, the versions are compared, and a mismatch raises
the "modified by an in-place operation" error. Ops only save what they need,
so for example `a * 2.0` saves nothing and `a` can be changed in place
afterwards.

There are 99 primitive differentiable Function classes. Many public ops
(`var`, `layer_norm`, `conv2d`, `cross_entropy`, ...) are compositions of
those primitives, so their gradients come from the primitives.

## The backward engine

`spindle/autograd/engine.py` runs reverse mode:

1. Find every node reachable from the outputs and count how many edges point
   at each one.
2. Start from the outputs with the seed gradients.
3. Take a node whose count has dropped to zero (all of its consumers are
   done), run its tensor hooks, call its `backward`, and add the results into
   the buffers of the nodes it points to.
4. Leaves end in `AccumulateGrad` nodes, which add into `.grad`.

`spindle.grad(outputs, inputs)` uses the same walk but captures gradients at
the input nodes instead of writing `.grad`, and skips nodes that cannot reach
any input. With `create_graph=True` the walk runs with grad mode on, so the
returned gradients have graphs of their own. Without it, nodes free their
saved tensors when done; a second backward through the same graph then
raises an error unless `retain_graph=True` was passed.

## In-place operations and views

An in-place method such as `y.mul_(2)` runs the out-of-place op on a
differentiable copy of `y`, writes the result into `y`'s memory, bumps the
version, and points `y.grad_fn` at the new node.

If `y` is a view, the base tensor's history must change too. spindle adds a
`CopySlices` node to the base: "the old base, with the view region replaced
by the new values". Its backward sends the gradient of the region to the new
values and the rest to the old base. Other views of the same base notice the
version change the next time their `grad_fn` is read and rebuild it from the
base with their `_view_fn`.

Writing in place to a leaf that requires grad (or to a view of one) is an
error while grad mode is on. Inside `no_grad()` it is allowed, which is what
optimizers do.

## Forward mode

`forward_ad.dual_level()` opens a level and `make_dual(x, t)` attaches a
tangent. Each op's `jvp` rule maps input tangents to the output tangent.
Linear ops apply themselves to the tangent; elementwise ops multiply by the
derivative; products use the product rule. Ops without a `jvp` rule get one
automatically: their `backward` is linear in the incoming gradient `u`, so
the Jacobian-vector product equals the gradient of `<backward(u), t>` with
respect to `u`. Tangent propagation is switched off while a tangent is being
computed, so rules do not recurse into themselves.

Forward-over-reverse (for Hessians) works because the backward ops are
ordinary ops: when their inputs carry tangents, so do their outputs.

## Function transforms

`spindle/func.py` builds `grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev`,
`jacfwd`, `hessian` and `vmap` on top of the engine. Nesting works by giving
each transform its own leaf (or an alias that stays connected to an outer
graph). `vmap` is a loop plus `stack`: correct, but not faster than a loop.

## Graph capture and the compiler

`spindle.compile(fn)` (`spindle/compiler/`) works in four stages.

1. **Trace.** `fn` runs once on real data with a tracer installed. Every
   `Function.apply` call is recorded as a node. Tensors that were not made by
   an op become graph inputs (the arguments), parameters (read by reference
   at run time, so optimizer updates are seen) or constants (copied at trace
   time). Python control flow is fixed at trace time. A new trace is made for
   each new combination of input shapes and dtypes.
2. **Passes.**
   - Dead code elimination drops nodes whose values never reach an output.
   - Constant folding evaluates nodes whose inputs are all constants.
   - Common subexpression elimination merges nodes with the same op, inputs
     and attributes. Keys keep `2`, `2.0` and `True` apart.
   - Fusion groups chains of elementwise ops. A producer joins its consumer's
     group when the consumer is its only user and both have the same output
     shape. Each group becomes one generated Python function that calls the
     numpy ufuncs with `out=` so intermediate results reuse one buffer.
   - Memory planning walks the final node list, works out when each value is
     last used (views keep their storage alive), and lets later values reuse
     buffers of values that are dead. Graph outputs always get fresh memory.
3. **Code generation.** The whole graph becomes one straight-line Python
   function (`compiled.source(*args)` shows it). Ops without a direct numpy
   ufunc call their `forward` through a small wrapper.
4. **Run.** Calls with the same signature reuse the generated function and
   its buffers.

Gradients can be compiled too: if `fn` calls `spindle.grad`, the backward
ops are recorded into the same graph, and the passes optimise forward and
backward together.

What the compiler does not do: it does not handle data-dependent control
flow, random numbers drawn inside `fn` are frozen, in-place writes to views
are rejected while tracing, and outputs of a compiled function carry no
autograd history.

## Neural network modules

`Module` (`spindle/nn/module.py`) registers `Parameter` and `Module`
attributes when they are assigned. `state_dict` collects parameters and
persistent buffers by dotted name; `load_state_dict` copies values back in
place and checks names and shapes. Layers are thin: a `Conv2d` holds its
weight and calls `functional.conv2d`.

Convolution is built from two linear primitives. `Unfold` copies sliding
windows into a `(N, C, *kernel, *positions)` array using numpy stride tricks;
`Fold` is its adjoint and adds windows back. A convolution is then `pad`,
`Unfold` and one `einsum` with the weight, and groups become an extra einsum
index. Pooling is `Unfold` followed by `amax` or `mean`. Because the
backward of `Unfold` is `Fold` and the other way round, convolutions are
differentiable to any order.

## Optimizers and data

Optimizers keep their state as numpy arrays and update parameters in place,
outside autograd, bumping the version counters. `DataLoader` shuffles with a
generator seeded by `seed + epoch`, so a run repeats exactly and each epoch
has its own order.

## File format

`spindle.save` writes an 8 byte magic string, a format version, a JSON
header, and the raw little endian array data, each array starting on a 64
byte boundary. The header mirrors the saved object (dicts, lists, numbers,
strings) with tensors replaced by references into a table of dtype, shape,
offset and size. `spindle.load` reads it back without pickle.

## How correctness is checked

- `tests/op_db.py` lists sample inputs for each op, including broadcasting,
  scalars and edge cases. `tests/test_gradcheck_ops.py` turns every sample
  into three checks in float64: first-order gradients, second-order
  gradients and forward-mode tangents, each against central finite
  differences.
- `tests/test_op_coverage.py` runs every sample with a log of which Function
  classes were called, and fails if any differentiable Function class in the
  package was never exercised.
- Property tests (`tests/test_properties.py`) use seeded generators of random
  shapes and random expression trees.
- Layers are compared with plain numpy implementations (LSTM, GRU,
  attention, convolution, batch norm, losses).
- Compiled functions are compared with eager runs, including a training step
  that computes gradients inside the compiled function.
