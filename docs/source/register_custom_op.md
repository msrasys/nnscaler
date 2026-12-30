# Customized Operator
[//]: # (# Register a new operator/function)

## Overview

During iterating the model, users may encounter the situation that some operator is failed to be traced by nnscaler concrete tracer. In this case, users can register this operator to nnscaler, then nnscaler will treat it as one simple operator instead of tracing into the sub-operators of this operator. The registration also tells nnscaler the feasible partition options of this operator.

Note, the registration only works for function while does not work for PyTorch Module, because nnscaler does not allow weight tensors to be managed by the registered operator. If you are dealing with a PyTorch Module, you can consider its underlying PyTorch function instead.

Taking `torch.nn.InstanceNorm2d` (or actually `torch.nn.functional.instance_norm`) as an example. Currently nnscaler does not support partitioning of this operator. If you use this operator in your model, you will see a warning message "Find unknown pytorch operation: torch.xxx.xxx" or "Set python runtime function: xxx". Then you can register this operator into nnscaler and specify its partition options as follows:

```python
import torch
import torch.nn as nn
import nnscaler
# you write a new function to wrap the operator.
# suggest to make all the argument of this function torch.Tensor,
# and *REMEMBER* to add type annotation for each input argument.

# the first argument of register is the annotation to indicate how this function can be partitioned,
# very similar to einsum expression. '^' means the corresponding dimension cannot be partitioned.
@nnscaler.register_op('n c h^ w^, c, c -> n c h^ w^', name='my_instance_norm')
def my_instance_norm(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    return nn.functional.instance_norm(input, weight=weight, bias=bias)
```

Here is another example to support a custom matmul operator:
```python
# file: custom_ops.py
def operator(x: torch.Tensor, w: torch.Tensor, h: float) -> torch.Tensor:
    out = torch.matmul(x, w)
    out = out.view(h, out.size(0) // h, out.size(1))
    return out

# file: main.py
import nnscaler
from custom_ops import operator
nnscaler.register_op('(h^ m^) kd+, kd+ n -> h^ m^ n', name='matmul_custom')(operator)
```


## API Explained

```python
def register_op(
    annotation: Union[str, Callable],
    name: Optional[str] = None,
    code_impl_pattern: str = 'import',
    *,
    emit_fn: Callable[[IRFwOperation, List[str], Dict[str, str], EmitContext], str] = None,
    transform_rules: Tuple[TransformRule] = None,
    input_gen_fn: Callable[[IRFwOperation], List[torch.Tensor]] = None,
    fake_fn: Optional[Callable] = None,
) -> Callable:
    ...
```

Register a function with dimension annotations.

This function is cooperated with nnscaler tracer. Users can only register global functions(which are defined in a module level, instead of ones defined inside a function / class or __main__ scope).

The annotation (`annotation`) specifies the number of inputs as `*args`,
and treat all the rest inputs as `**kwargs`.

For tensor-type inputs, the annotation should be a string of identifiers separated by space, e.g., `'a b'`;
For non-tensor-type inputs, the annotation should be specified '?'.

This function can be used as a decorator or a function.
Here are several Examples:

```python
import nnscaler
from third_party import func

nnscaler.register_op('a (b c) -> (a b) c')(func)
```

or,

```python
import nnscaler
from third_party import func

@nnscaler.register_op('a (b c) -> (a b) c')
def func(x, b = 4):
    ...
```

or,

```python
import nnscaler
from third_party import func

def anno_fn(*inputs, **kwargs):
    return 'a (b c) -> (a b) c'

nnscaler.register_op(anno_fn)(func)
```
This function has the following parameters:

- `annotation` (`str | Callable`): operator annotation, it can be:
    - op annotation: e.g., 'a (b c) -> (a b) c'
    - a callable function that generates op annotation (str). The function
    taks inputs and kwargs as arguments and returns the operator annotation.
- `name` (`str | None`): operator name. Only usable when `node_repr` is a string.
- `code_impl_pattern` (`str`): It can only be 'import' or 'source'. If 'import' (default), will generate code with import statement. If 'source', will take the source code directly.
- `emit_fn` (`Callable`): special emit function for codegen, it accepts the node, repred args, repred kwargs and an
    `nnscaler.EmitContext` as input and returns the generated code. Check nnscaler/customized_ops/ring_attention/zigzag_attn.py for more details.
    Default: None.

    When `runtime_ngpus > plan_ngpus`, the plan is replicated over scale units and nnScaler generates one code file per
    plan device that is shared by all scale units, so the scale unit index is unknown at codegen time. `EmitContext`
    describes the device position (`plan_devid`, `plan_ngpus`, `runtime_ngpus`) and offers `ranks(plan_ranks)` /
    `scale_unit_ranks` to emit process groups: they return literal rank lists when the scale unit index is known and
    runtime expressions based on `self.scale_unit_index` otherwise, so one `emit_fn` serves both cases.

    ```python
    def emit_ring(node, args, kwargs, ctx: nnscaler.EmitContext) -> str:
        kw_pairs = [f'{k}={v}' for k, v in kwargs.items()]
        kw_pairs.append(f'process_group={ctx.scale_unit_ranks}')  # all devices of the current scale unit
        return f"{node.signature}({', '.join(list(args) + kw_pairs)})"
    ```

    The legacy signature `(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs)` is still accepted. Because it
    hard-codes runtime ranks, a graph using such an operator is generated once per runtime rank (with a warning),
    which is slower for large `runtime_ngpus`.
    An `emit_fn` that can be called with 4 positional arguments is always treated as the `EmitContext` style,
    including a legacy one whose rank parameters have default values.
    To keep the legacy behavior, all 6 parameters must be required.
- `transform_rules` (`Tuple[TransformRule]`): a tuple of special TransformRules which will be used when partitioning the node.
    Default: None.
- `input_gen_fn` (`Callable`): input generator function for profiler, this function accepts the IRFwOperation as input and returns
    the list of input tensors, which is used during operator profiling. kwargs are same as that in the input node. By default, nnScaler's
    profiler will use `torch.rand` for floating point data types and `torch.zeros` for special types like `torch.int64` and `torch.bool`.
    However, input tensors' contents may influence operator's behavior and speed dramatically.
    Take function `nnscaler_moe_gmm` in `examples/deepseek_coder_v2_lite/modeling/modeling_deepseek_modifier.py` as an example. It dispatches
    tokens (`hidden_states`) to experts according to another input tensor `topk_idx`. In most of the training time, tokens are distributed
    evenly among experts with indices in `[local_expert_start, local_expert_end]`. Since `top_idx`'s type is `torch.int64`, if we generate
    it with `torch.zeros` then all of the tokens are dispatched to the 1st expert, which can be ilegal and far from the real profile statistics
    of the operator. By using `input_gen_fn`, we can provide compatible input tensors to the profiler so that the solver can generate a
    good distributed plan.
    Default: None.
- `fake_fn` (`Callable | None`): a lightweight substitute function used during tracing instead of the real runtime function.
    It must have the same signature (inputs and outputs, and `requires_grad` flags of all outputs) as the runtime function so that the two are interchangeable.
    If `fake_fn` is `None`, the runtime function is called directly during tracing.
    This is useful when the runtime function contains operations that cannot run during tracing
    (e.g., distributed communication ops, or functions that raise errors outside their intended environment).
    **Note:** `fake_fn` is not supported for `torch.autograd.Function`. If you need a fake function for an autograd op,
    wrap it in a plain function and register the wrapper instead.
    Default: None.
- `data_dependent_shape` (`bool`): whether the lengths of output dimensions annotated with `'?'` depend on the runtime
    values inside input tensors (e.g., `nonzero`-like ops or boolean-mask selection) rather than only on input shapes
    and arguments. When `True`, those `'?'` output dimensions are always tracked as dynamic even if all input shapes
    and non-tensor arguments are constant. Default: `False`.
- `shape_fn` (`Callable | None`): optional callback to specify symbolic output shapes or scalar relationships
    that cannot be expressed by the Einstein annotation alone (e.g., `(x.shape[1] - 1) // stride + 1` for a `'?'`
    dimension). It receives the same inputs and kwargs as the operator, with tensors wrapped in lightweight proxies
    whose `.shape` / `.size()` yield `SymDim`s supporting `+`, `-`, `*`, `//` (static `SymDim`s also allow
    comparisons and conversions by value, while dynamic ones raise `TypeError`), integer `IRObject` kwargs (and
    integer elements of dynamic `list`/`tuple`/`dict` `IRObject` kwargs) wrapped as `SymDim`s, and dynamic
    non-integer arguments (`bool`, `str`, `float`, `None`) wrapped in a guard that raises `TypeError` if branched on
    or converted (avoid identity checks like `is None` on dynamic arguments since Python cannot intercept `is`).
    For dynamic container `IRObject`s, element values are tracked dynamically while the container structure itself
    (`len(...)`, truthiness, dict keys) is assumed fixed as traced (as with `tensor.shape`); if a container's length
    itself varies at runtime, return `None` for any output dimension that depends on it.
    Return a shape tuple for a single output, or a tuple of per-output specs for multiple outputs: use `None` for
    dims left to the annotation, and note that returning a plain `int` declares that dimension as constant.
    Default: `None`.

## Fake Function (`fake_fn`)

When registering a custom operator, nnscaler needs to **trace** (execute) the function once to understand its computation graph. However, some functions cannot run during tracing:

- Functions that use distributed communication (e.g., `torch.distributed.all_reduce`)
- Functions that intentionally raise errors outside their `torchrun` runtime environment
- Functions that read tensor values (`.item()`, `nonzero`, data-dependent branches) or lack a meta kernel
  (e.g., numpy code or custom CUDA kernels) when `trace_strategy='meta'`. The `fake_fn` fixes the output
  shapes, matching nnScaler's requirement that the traced graph is static.

In these cases, you can provide a `fake_fn` — a lightweight stand-in that produces the correct output **shapes, types and `requires_grad` flags** without performing the real computation.

### Requirements

1. `fake_fn` must have the **same input signature** as the runtime function
2. `fake_fn` must return outputs with the **same shapes and types** as the runtime function
3. `fake_fn` must set the **same `requires_grad` flags** on its outputs as the runtime function
4. `fake_fn` should be **simple and fast** — it only runs during tracing, not during training
5. `fake_fn` must **work on the device of its inputs, including CPU**. Create outputs on the inputs' device
   (`x.new_empty(...)`, `device=x.device`). Under `cuda_run_cpu_offload` and `reuse_cache` the trace keeps
   tensors on CPU and calls `fake_fn` with them directly, without a round trip through CUDA. Its result is
   never reused from the `reuse_cache` cache, so it may read input values to decide the output shape.
6. `fake_fn` is **not supported** for `torch.autograd.Function`


### Example: Distributed Communication Op

```python
import torch
import torch.distributed as dist
import nnscaler

def fake_allreduce_linear(x: torch.Tensor, weight: torch.Tensor):
    # Just compute the linear part — skip the all-reduce
    return x @ weight.T

@nnscaler.register_op('a b, c b -> a c', fake_fn=fake_allreduce_linear)
def allreduce_linear(x: torch.Tensor, weight: torch.Tensor):
    out = x @ weight.T
    dist.all_reduce(out)  # Cannot run during tracing
    return out
```

### Fake Function for a Built-in Operator

Use `update_op` to override metadata for an existing tracer leaf or registered
operator, for example with a lightweight implementation for tracing:

```python
def fake_add(x, y, *, alpha=1):
    return x

nnscaler.update_op(torch.add, fake_fn=fake_add)
```

`update_op` can also override `op_create_fn`, `code`, `emit_fn`, and
`input_gen_fn`. Omitted fields keep their current behavior; `None` removes a
customized override. Removing `op_create_fn` requires an existing tracer leaf
or system creator to fall back to.

Updates cover discovered PyTorch identity aliases and same-name `torch` /
`torch.Tensor` methods: updating `torch.add` also updates `torch.Tensor.add`.
Different functional wrappers, in-place counterparts, and `operator` functions
are not inferred as aliases. Custom operators and Autograd `Function.apply`
use a single canonical signature.

Dunder paths are excluded: `Tensor.__add__` and `Tensor.__pow__` are rejected.
If a dunder attribute is the same object as an ordinary method (for example,
`Tensor.__abs__ is Tensor.abs`), it is accepted under the ordinary name only.

An existing leaf does not need a dedicated IR creator to use `update_op`.
Use `register_op` for a new Python operator that would otherwise be traced
through. Functions reached only through the generic `__torch_function__`
fallback are not supported; they must first become explicit wrapped leaves.

The fake function is only executed during tracing. The traced graph and
generated code continue to use the original operator.

### When You Don't Need `fake_fn`

If your function can run normally during tracing (e.g., it only uses standard PyTorch ops), you don't need `fake_fn` — just omit it:

```python
@nnscaler.register_op('a b, b c -> a c')
def my_matmul(x: torch.Tensor, w: torch.Tensor):
    return torch.matmul(x, w)
```

## Call-Site Fake Results (`trace_fake`)

`fake_fn` replaces the execution of every call of a registered operator. `nnscaler.trace_fake` does the
same for a single call site of any operator the tracer records as a node: while tracing, the operator is
not executed and the given fake stands in for its result. It is meant for operators that read tensor
values (`torch.nonzero`, `.item()`, `torch.where(mask)`, a `bool()` condition), which cannot run under
`trace_strategy='meta'` and raise an error naming the operator; for example the per-expert
`torch.where(expert_mask[i])` of a Mixture-of-Experts router.

```python
import nnscaler

# before
idx, top_x = torch.where(expert_mask[expert_idx])
# after: the fake has the shapes, dtypes and requires_grad of the real result
idx, top_x = nnscaler.trace_fake(
    torch.where, (torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)),
    expert_mask[expert_idx])
```

- The fake must have the **same shapes, dtypes and `requires_grad` flags** as the real result, for every
  output of a multi-output operator: it is what the rest of the trace, and so the generated program, is
  shaped by. A fake with the wrong shape, dtype or `requires_grad` is not detected during tracing and
  surfaces as a runtime mismatch.
- The graph still records `torch.where` with the original arguments; the generated code calls the real
  operator and `trace_fake` never appears in it.
- The fake is the trace value under every strategy, exactly like `fake_fn`. Outside of tracing the
  operator runs and the fake is ignored.
- The fake must carry data: cpu or cuda tensors, Python values for `.item()` / `.tolist()`, or tuples of
  them for multi-output operators. Tensor methods are passed unbound, `trace_fake(torch.Tensor.item, 3, x)`;
  conditions as `trace_fake(bool, True, mask.any())`. In-place operators are not supported.
- A callable fake is called with the same arguments as `fn` and its return value is used, which lets the
  fake follow the input shapes:
  `nnscaler.trace_fake(torch.nonzero, lambda mask: torch.zeros(mask.numel(), 1, dtype=torch.long), mask)`.
  It sees the arguments as the trace does (meta tensors under the meta strategy), so it may use shapes and
  dtypes but not values, and must allocate on cpu.
- `fn` must be an operator the tracer records as a node: a torch function, a tensor method, a builtin, a
  registered operator or the `apply` of an `autograd.Function` (`trace_fake(MyFn.apply, fake, x)`). A plain
  Python helper is rejected, since it would become one opaque node instead of being traced into; put
  `trace_fake` on the data-dependent operator inside the helper.
- The body of a registered operator or of an `autograd.Function` is not traced, so a `trace_fake` inside
  it simply runs the operator. Give the whole operator its stand-in instead: `fake_fn` for a registered
  operator, `trace_fake(MyFn.apply, ...)` for an autograd function.

Prefer `update_op(fn, fake_fn=...)` when every call of `fn` can share one stand-in, and
`register_op(..., fake_fn=...)` when a whole helper function should become one operator.

## `torch.autograd.Function`

If you are using `torch.autograd.Function`, you should register it(internally its `apply` function is registered).
Otherwise it will be replicated by default, which may lead to poor performance.

```python
import torch
import nnscaler

annotation = ...

@nnscaler.register_op(annotation)
class MyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args, **kwargs):
        ...  # your forward implementation

    @staticmethod
    def backward(ctx, *grad_outputs):
        ...  # your backward implementation
```
If you can't use class decorator, you can also register like this:
```
nnscaler.register_op(annotation)(MyFunction)
```
or
```
nnscaler.register_op(annotation)(MyFunction.apply)
```

**Note:** `fake_fn` is not supported for `torch.autograd.Function`. If you need a fake function for an autograd op, wrap it in a plain function and register the wrapper:

```python
class MyAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ...  # real implementation
    @staticmethod
    def backward(ctx, grad):
        ...

def fake_my_op(x: torch.Tensor):
    return x  # lightweight substitute

@nnscaler.register_op('* -> *', fake_fn=fake_my_op)
def my_op(x: torch.Tensor):
    return MyAutograd.apply(x)
```

## `torch.compile` functions

If you are using `torch.compile` for better performance, you must register the function to avoid tracing into the compiling logic, which will cause the tracing to fail.
```python
import torch
import nnscaler

@torch.compile
def my_function(x: torch.Tensor) -> torch.Tensor:
    return x * 2

nnscaler.register_op('* -> *')(my_function)
```

On PyTorch >= 2.6, nnScaler automatically runs tracing under `torch.compiler.set_stance('force_eager')`, so registered `@torch.compile` functions execute eagerly during tracing (avoiding redundant trace-time compilation and Dynamo interactions with tracer device redirection) and still compile normally at runtime.

On PyTorch < 2.6, `torch.compile` still runs during tracing. If a compiled leaf contains code that triggers a Dynamo graph break or frame skip during tracing (for example, inside a `torch.autograd.Function.forward`), provide a lightweight `fake_fn` when registering the operator.

## Dimension Annotion Operations

An operator has (multiple) input tensors and (multiple) output tensors.
Each tensor can be annotated with dimension annotations (DimAnno) using `identifiers`.
The same `identifier` indicates the they have the same real length.

### Dimension Annotation

  e.g., 'a+', 'ab^', 'cd', '(ab+ c^ d)', '64'

A dimension of a tensor can be annotated by {identifier}{reduction} template.

An `identifier` must be one of:
  1) symbolic annotation that must match with the criteria of python str.isidentifier.
  2) numeric string that must match with python str.isdecimal. This indicates the shape is the same value
     numeric string will always have '^' reduction type'

Special identifier:
  1) '*': this special identifier indicates the dimension is dynamic, which will automatically get expanded given the shape
  2) '?': this special identifier indicates the value is can only be replicated, no matter it is a tensor or a non-tensor.
  3) '/': this special identifier is only used as a whole-shape shortcut of '?:/' and in gradient behavior modifiers such as ':/identifier'. It indicates the value can only be replicated, and its gradient should be replicated instead of reduced, no matter it is a tensor or a non-tensor. See [Gradient Behavior](#gradient-behavior-during-partitioning) for details. It should not be used as a regular dimension identifier inside multi-dimension annotations.

A `reduction` can be a set of {'', '+', '^'}:
  '' indicates this dimension can be partitioned, and each output should have this dimension.
  '+' indicates this dimension can be partitioned, and each output doesn't have this and need to do sum-reduction.
  '^' means this dimension cannot be partitioned.

A dimension can also be annotated with inner-dimensions using brackets, i.e., '(' and ')'.
The value of inner dimension needs to be inferrable, or indicated by function args (of same name).

Please be very careful when you use '?'. If it depends on the tensor input,
then the tensor input should be marked as non-partitionable.

Example 1:
```python
@nnscaler.register_op('a^ b^ -> a^ b^, ?')
def op1(x: torch.Tensor):
    x = ...
    y = some_func(x)
    return x, y
```

Example 2:
```python
@nnscaler.register_op('a b -> a b, ?')
def op1(x: torch.Tensor):
    x = ...
    y = 10
    return x, y
```

In Example 1, as `y` has dependency on `x`, its value will be wrong if we partition `x`.
So `x` should be marked as non-partitionable.

In Example 2, `y` is a constant, and its value is independent of `x`.
So we can mark `x` partitioned.

### Shape Annotation

  e.g., `'a (c+ d^) e'`

A shape annotation consists of dimension annotation separated by (multiple) spaces.

A shape annotation may also include tensor-level gradient control after a `:` separator. See [Gradient Behavior](#gradient-behavior-during-partitioning) for details.


### Operator Annotation

  e.g., 'm k+, n k+ -> m n', '4 k+, k+ d -> 8 d', '* d^, s -> * s'

  An operator can be annotated with input shape annotations and output shape annotations.

  '->' seperates the inputs (left) and outputs (right) and ',' separates each input and output tensor.

  Each identifier in an output tensor annotation must be:
  1) present in the input tensor annotations
  2) a numeric string
  3) a same-named integer argument of the operator (e.g., `'a -> a n'` with `n: int`)
  4) `'?'` for a dimension of unknown, non-partitionable length

### Operator Partitioning Rule:

  1) Spatial Partition (dimension with '' reduce type):
      tensors can be uniformly partitioned on dimensions having spatial reduction type.
      other tensors in the operator that don't have this dimension will be replicated.

  2) Value Partition (dimension with '+' reduce type):
      * tensors can be uniformly partition on dimensions having numerical reduction type
      * other tensors in the the operator that don't have this dimension will be partitioned numerically.

  3) Illegal Splitting (dimension with '^' reduce type):
      * tensors can not be partitioned on dimensions having '^' reduction type.

### Hidden dimension

  Sometimes user need to reshape the tensor by splitting a dimension into multiple dimensions. For example, a tensor of (1024, 8) size needs to be reshaped into the shape of (8, 128, 8):

  ```python
  # annotation: (h t) k -> h t k
  def reshape(tensor: torch.Tensor, h : int = 8) -> torch.Tensor:
      out = tensor.reshape(h, tensor.size(0) // h, tensor.size(-1))
      return out
  ```

  This can be represented by annotating a dimension using brackets `()`. The bracket contains multiple identifiers (and their reductions), like `'(h t)'` here for the first dimension of the input tensor. To help the system infer the length of `h` and `t` in the annotation, the function requires a same-named integer argument `h` or `t` (`h=8` here in the example). Only identifiers whose lengths cannot be determined from standalone input tensor dimensions (i.e., hidden-dimension identifiers and output-only identifiers) are resolved from same-named integer arguments; if an identifier is given by both a standalone input dimension and a same-named argument, their lengths should be equal, as the result depends on the order of the inputs: if the standalone dimension comes in an input before the bracketed dimension, its length is used and the argument is ignored; otherwise the argument is used, and a standalone dimension of a different length makes the annotation not match.

## Inplace Operators

We assume the module is SSA (static single-assignment), which means you should avoid change the input tensors inplace in your custom operators.

However, if you have to do this, it's your responsibility to make sure the inplace operation is correct. And to help us track the dependencies between tensors, you must return all the input tensors that are changed in the custom operators.

```python
# this is wrong
# because x is changed inplace, but it is not returned.
@nnscaler.register_op('*, * -> *', name='inplace_operator)
def inplace_operator(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x.add_(y)
    z = x + y
    return z

# this is correct
@nnscaler.register_op('*, * -> *, *', name='inplace_operator)
def inplace_operator(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x.add_(y)
    z = x + y
    return x, z
```

## Optional Tensor Input

If you have an optional tensor input, you should tell `nnscaler` how this optional tensor will be used.

There are two cases:

1. The optional tensor can only be replicated. In this case, you should use '?' as the identifier.

```python
@nnscaler.register_op('a^ b^, ? -> a^ b^', name='optional_tensor')
def optional_op(x: torch.Tensor, y: Optional[torch.Tensor]) -> torch.Tensor:
    out = torch.triu(x)
    if y is not None:
        out += y
    return out
```

2. The optional tensor can be partitioned. In this case, you should use an annotation function to tell `nnscaler` how to partition the optional tensor when it is not None.

```python
def anno_fn(*inputs, **kwargs):
    if inputs[1] is None:
        return '*, ? -> *'
    else:
        return '*, * -> *'

@nnscaler.register_op(anno_fn, name='optional_tensor')
def optional_op(x: torch.Tensor, y: Optional[torch.Tensor]) -> torch.Tensor:
    if y is None:
        return x
    return x + y
```

Please note the value of the optional tensor should be consistent in runtime and tracing time. Which mean if the value of the optional tensor is `None` in tracing time, it should always be `None` in runtime, and if the value of optional tensor is not `None` in tracing time, it should always not be `None` in runtime. It may cause runtime error if the consistency is not guaranteed.


## Gradient Behavior During Partitioning

When nnscaler partitions an operator across multiple devices, the backward pass may require additional communication to produce correct gradients. Understanding when and why this happens is important for writing correct annotations.

### Default Behavior: Gradient All-Reduce

Consider a matrix multiplication `X = M @ N`, where `M` has shape `(a, b)` and `N` has shape `(b, c)`. The annotation is `'a b+, b+ c -> a c'`.

**Spatial Partition** (splitting on `a`):
Splitting on `a`:
- `M` is split along dim 0 into `M1, M2`
- `N` is replicated
- Forward: `X1 = M1 @ N`, `X2 = M2 @ N`
- Backward: given grad `Y1` for `X1`, grad for `N` is `M1^T @ Y1`. But this is only a **partial** gradient — the other device computes `M2^T @ Y2`. The full gradient for `N` requires an **all-reduce** (sum) across devices.

This is the default: when an input is replicated but the operator is partitioned, nnscaler automatically inserts an all-reduce for that input's gradient.

**Value Partition** (splitting on `b`):

Splitting on `b`:
- `M` is split along dim 1: `M1, M2`
- `N` is split along dim 0: `N1, N2`
- Forward: `X = M1 @ N1 + M2 @ N2` (results are summed via all-reduce)
- Backward: given grad `Y` for `X`:
  - grad for `M1` = `Y @ N1^T` (correct, no communication needed)
  - grad for `N1` = `M1^T @ Y` (correct, no communication needed)

  Each device already has the full `Y`, so each device can independently compute the correct gradient for its local partition. **No gradient all-reduce is needed.**

### Skipping Gradient All-Reduce: `: /identifier`

Sometimes the default all-reduce is unnecessary or even harmful. Common cases:

1. **The operator handles gradient reduction internally** (e.g., a custom `torch.autograd.Function` that does its own all-reduce in backward).
2. **The operator's math makes the all-reduce redundant** (e.g., value partition as shown above, or customized expert parallelism operators where gradients are already correct per-device).

In these cases, you can annotate inputs to skip gradient all-reduce using the `: /identifier` syntax after the dimension annotations:

```
'<dim_annotations> : /<identifier1> /<identifier2> ...'
```

**Syntax variants:**

| Annotation | Meaning |
|---|---|
| `'a b : /x'` | Skip grad all-reduce for this input when partitioning on `x` |
| `'a b : /x /y'` | Skip grad all-reduce when partitioning on `x` or `y` |
| `'a b : /'` | Skip grad all-reduce when partitioning on any identifier (wildcard) |
| `'/'` | Shortcut for `'?:/'` — input is replicated and never grad-reduced |

**Example: Rotary Position Embedding**

The function `apply_rotary_pos_emb(q, k, cos, sin, position_ids)` takes query `q` of shape `(b, h, s, d)` and key `k` of shape `(b, m, s, d)`. When we split on `m`, `q` is replicated — normally this would trigger a gradient all-reduce on `q`. But because the rotary embedding only rotates each head independently, the partial gradient for `q` from one partition is already the full correct gradient. So we annotate:

```python
@nnscaler.register_op('b h s^ d^ : /m, b m s^ d^ : /h, s^ d^, s^ d^, s^ -> b h s^ d^, b m s^ d^')
def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    ...
```

- `'b h s^ d^ : /m'` — when splitting on `m`, don't all-reduce `q`'s gradient
- `'b m s^ d^ : /h'` — when splitting on `h`, don't all-reduce `k`'s gradient

Without these annotations, nnscaler would insert unnecessary `identity_allreduce` adapters in the generated code, leading to wrong results.

### Summary Table

| Partition Type | Input Role | Gradient Behavior |
|---|---|---|
| Spatial | Partitioned input | No all-reduce needed (gradient is local) |
| Spatial | Replicated input | **All-reduce** by default |
| Value | Partitioned input | No all-reduce needed |
| Value | Replicated input | **All-reduce** by default |
| Any | Marked with `: /id` | Skip all-reduce when splitting on `id` |
| Any | Marked with `: /` | Skip all-reduce for any partition |
| `'?'` | Replicated only | Normal all-reduce if needed |
| `'/'` | Replicated only | **No** all-reduce (shortcut for `'?:/'`) |
