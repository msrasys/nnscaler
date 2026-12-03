# Concurrent module streams

`ComputeConfig.module_streams` schedules independent work inside a compiled
segment. For MoE overlap, `stream='default'` keeps computation on the caller's
current stream while the backend runs communication on its own stream. Ordinary
independent modules can also use named streams. The compiler preserves pipeline
order and checks data dependencies, mutations and checkpoint boundaries.

```python
from nnscaler import ComputeConfig, ModuleStreamRule

config = ComputeConfig(
    plan_ngpus=2,
    runtime_ngpus=2,
    module_streams=(ModuleStreamRule(
        module='*.shared', stream='default',
        launch_after='*.dispatch',
        overlap_backward=True, backward_on='*.combine',
    ),),
)
```

`module` matches qualified module paths. Launch anchors are signature globs
inside the enclosing invocation; repeated calls have independent boundaries.
For a whole module or checkpoint the search starts at its parent. Operator
selectors and cooperative weight gradients also search the selected invocation.
If a scope has no candidate, the planner searches its enclosing invocation. The
first scope containing candidates must contain a unique matching anchor.
`split_before` names a child relative to the selected module. Omit the split and
resume fields to move a whole branch. `launch_after`/`resume_after` capture input
readiness before their anchors and submit the branch afterwards. Without a
launch anchor, the branch stays in its original position.

For communication operators, register a submission/binding implementation:

```python
from nnscaler import AsyncResult, register_async_op

register_async_op(dispatch, submit=enqueue_dispatch, complete=bind_dispatch,
                  supports_backward=True, abi=1)
```

`enqueue_dispatch(*args, **kwargs)` returns `AsyncResult(prepared, wait)`. It
submits communication and protects storage used on its private streams. `wait()`
joins that work to the consuming stream. `bind_dispatch(prepared, *args, **kwargs)`
then attaches the operator's autograd behavior without submitting it again.
It must use the supplied inputs, which can include backward-ordering identities.
Differentiable preparation, such as selecting routing probabilities, may run
during submission; the transport's controlled input edge is bound at completion.
Such preparation can change autograd's ready-queue order. Its binding can use
`runtime.backward.prioritize_backward` with the original input boundaries to
keep the caller's backward submission ahead of the side branch.

The registration defaults to forward submission. A backend implementing the
backward launch protocol below declares `supports_backward=True`. A synchronous
fallback for a scheduled backward anchor can call
`runtime.backward.require_async_backend("backend name")` before executing.
Increment `abi` when a backend changes the interface expected by generated
code. Each rank records the capabilities used by its schedule and checks them
on cache reuse and module load. `MATCH` reports incompatible registrations
and `MOO` regenerates the schedule.

By default NNScaler also guards submitted inputs and payloads until the join.
A backend that already records **all** input/output storage on its private
streams and the caller, and retains opaque owners, may return
`AsyncResult(..., manages_lifetime=True)` to avoid redundant traversal. This is
an explicit backend ownership contract; other operators keep the default guard.

For registered async operators, after-launch rules emit submission first, then
the independent module, then completion. The compiler keeps inputs alive across
these phases and validates that the module does not consume unfinished outputs.
An exception in the module still joins submitted work before releasing storage.

Use `stream='default'` with `launch_after` to run a branch on the current
computation stream between the backend submission and its result wait. This
mode uses the backend's communication stream and works with eager branches.
The branch can resume after another async operation when it has a split.

`operators` optionally selects signature globs inside a module invocation.
Exclusive local layout adapters and builtin metadata reads follow that branch;
other producer computations do not move implicitly. Operator selection cannot
split a module or select a recomputation region.

Code generation reports how many placements each rule produced across all
ranks. A rule absent on one pipeline stage can still match on another. A
warning identifies a rule that produces no placement anywhere; such a rule
leaves ordinary execution intact. Each generated
rank file records its counts in policy order in the `nnscaler stream rule hits`
header. Split forward chunks count as separate placements.

When a selector picks discontiguous operators, the planner checks the complete
interval crossed by the moved operators for mutations and other unsafe
operations. The caller joins a named-stream reader before a later in-place
write that could alias its inputs, including a write through a view. This
conservative join also covers writes whose storage identity is unknown at
compile time.

Rules can also be supplied as JSON through `NNSCALER_MODULE_STREAMS`. Resolved
rules and their compiler ABI are serialized in the compute configuration and
invalidate generated-code reuse when changed. Regenerate plans made with older
experimental launch modes. ZeRO 0/1 are supported.

`ComputeConfig.max_pending_backward_tasks` optionally bounds CPU submission of
complete scheduled CUDA backwards. Its environment default is
`NNSCALER_MAX_PENDING_BACKWARD_TASKS` (`0`, unlimited). A positive limit waits
for the oldest backward's caller-stream completion before submitting another.
This limits storage awaiting cross-stream reclamation without changing the
pipeline order or concurrency inside a backward. The setting is serialized in
the generated package and requires regeneration; split `use_fbw` tasks are not
supported. The corresponding runtime scope is `runtime.stream.cuda_task_queue`;
all side-stream work must be joined to its caller before leaving the scope.

## Backward and checkpoint readiness

With `stream='default'` and `launch_after`, set `overlap_backward=True` to
schedule the independent backward after the async backend submits. The backend
captures its launch point in forward and records readiness immediately before
submitting backward communication.

`backward_on` can select a later anchor independently of forward placement.
The compiler retains the required graph edges and prioritizes the selected
backward branch without moving its input or parameter accumulators. The anchor
must remain on the caller stream and follow all selected forward chunks.

For caller-stream backward overlap, the cooperating backend invokes its custom
autograd Function with `nnscaler.apply_async_backward(Function, *args)`. It
captures the launch point in forward and returns
`nnscaler.finish_async_backward(point, event.current_stream_wait, gradients)`
after submitting its backward transport. Pass `None` for a synchronous result.
The input boundary releases independent backward work, joins the result event
and then publishes the gradients to their consumers. Each invocation and
autograd task owns its gradients. The backend must keep every input and output
storage safe on its private stream until completion.

```python
ModuleStreamRule('*.mlp', stream='experts', recompute_only=True)
```

A recompute-only rule keeps the original forward placement and selects the
stream for a complete non-reentrant checkpoint replay. Each backward consumer
waits for the reconstructed tensors and protects their storage lifetime.
For backward overlap with async communication, use a caller-stream prefetch
rule. It can reuse a registered checkpoint tail with `recompute_saved_state=True`.

## Runtime branch API

An existing checkpoint can also replay at a later registered async operator:

```python
ModuleStreamRule('*.expert', stream='default', recompute_only=True,
                 recompute_prefetch_on='*.combine',
                 recompute_prefetch_phase='backward',
                 recompute_prefetch_bytes=8 * 1024**3)
```

Checkpoint prefetch requires saved-tensor hook inspection, introduced in upstream PyTorch 2.8.
NNScaler checks this capability when configuring a rule with `recompute_prefetch_on`.
Remove the prefetch rule to keep ordinary on-demand checkpoint replay on older builds.

The phase is `forward` or `backward`. Replay keeps the original checkpoint
operations and belongs to the same forward invocation. Prefetches on each device
share a byte counter. Each policy keeps its own fixed admission limit against
that counter. An exhausted budget leaves saved inputs packed for ordinary lazy replay.
`stream='default'` runs replay on the caller before installing the backend's
result wait. Forward prefetches join before
the segment returns; saved inputs and parameters retain their version checks.
Nested checkpoints, higher-order gradients and graph capture are unsupported.
As with module streams, custom operators in the selected checkpoint must be pure.

For backward prefetch, the backend calls the captured launch point's
`record_ready()` before submission and `submitted()` immediately afterwards,
before waiting for communication results. This also supports an aggregate launch
point shared with other backward branches.

Custom backends can manage their own phases through `ModuleStreams`:

```python
from nnscaler import ModuleStreams

with ModuleStreams() as streams:
    with streams.fork('branch', 'compute', inputs):
        result = compute(*inputs)
    streams.publish((result,))
    streams.join('branch')
```

Forks wait for their input producers; joins use the individual region's event.
`publish` protects output storage and opaque owners through their consumers.
`stream(name)` returns a shared named stream on the current device.
`handoff(name, tensors)` orders that stream after the current producer and
places tensor backward edges there without adding GPU arithmetic.
`after_backward(value, dependencies, point=None)` adds control edges carrying
no tensor gradients, avoiding a premature wait on an asynchronous consumer.

Declare an operator that manages internal streams with
`ComputeConfig(..., multi_stream_ops=('my_backend.operator',))` or
`NNSCALER_MULTI_STREAM_OPS`. This enables scheduled lifetime protection on all
pipeline ranks and codegen workers. The operator still owns its CUDA ordering
and must join its forward work before the next microbatch uses the caller.

Explicit module/checkpoint scopes manage their own cross-stream lifetimes and
do not enable whole-plan `track_stream` processing. Unmanaged internal streams
and explicit scheduler streams keep the conservative executor protection.

## Cooperative weight gradients

Cooperative operators can also be selected by the compiler:

```python
ModuleStreamRule(
    '*.expert.compute', operators='*.expert_ffn',
    stream='default', weight_backward_only=True, backward_on='*.dispatch',
)
```

This keeps forward placement and checkpointing intact, wraps matching operators
in a weight-gradient scope, and establishes the parameter gradient stream before
reducer hooks are built. Thus parameter publication does not insert a dW wait
onto the unrelated dX path. The selected backend must bind every trainable
parameter through `prepare_weight_backward`; unsupported operators fail explicitly.
Recomputed calls use the original parameter values and do not publish gradients
from the discarded replay graph. Weight-only rules cannot also move forward work.

`backward_on='*.dispatch'` delays caller-stream dW until an earlier async
operator's backward has submitted communication. The compiler requires that
anchor to be an upstream dependency outside the selected checkpoint. Parameter
aliases carry autograd control edges. The backend submits ready dW on its caller
before it installs the communication result wait. Deferred callbacks and
their inputs belong to one backward task. This also preserves partial-gradient
requests and the original checkpoint boundary. The anchor must be a registered
async operator using `capture_async_backward()`, `record_ready()` and
`finish_async_backward()`.

`accumulate_weight_grads=True` allows a cooperative backend to add directly to
native parameter gradients, avoiding a temporary dW buffer and its final add.
CUDA parameters must have exclusive compiler-proven affinity to the dW stream.
The caller rule prepares new gradient edges on the active stream. Existing
autograd nodes and reducer hooks retain their original stream affinity.
For caller-stream dW, direct accumulation also requires a previous ordinary
publication by the same leaf node on the device's physical default stream.
Changing the caller stream or replacing an existing gradient buffer uses
ordinary publication; a later backward can reuse the newly verified buffer.
Tensor hooks, reducer-owned parameters and partial `autograd.grad` requests
retain ordinary gradient publication. This option requires serialized backward
tasks and does not support custom AccumulateGrad node hooks. Callbacks always
add to the supplied buffer, which may contain earlier microbatch contributions.

`WeightGradientAccumulator(stream, parameters)` is a context manager scoped to
one forward invocation. A cooperative backend binds parameters using
`prepare_weight_backward(parameters)` before its autograd `Function.apply` and
uses the returned parameter aliases. In backward,
`binding.accumulate(callback, inputs)` supplies zero-initialized gradient buffers
on first use; the callback adds contributions and returns those same buffers.
Buffer dtypes follow each parameter's `grad_dtype`, or its ordinary dtype.

An unanchored cooperative operator can also accumulate dW on a named stream. Ordinary autograd/reducer edges
publish the accumulated result once, after all contributors have registered.
`binding.defer(callback, inputs)` supports a callback returning fresh gradients,
with an additional accumulation copy. Frozen parameters may appear in backend
calls but must not belong to the accumulator's trainable parameter set.
Retained backwards get fresh buffers; pruned parameter paths release theirs.
No task is carried into another microbatch or optimizer step. Higher-order
backward, CUDA graph capture and concurrent backwards of one region are unsupported.

## Migrating earlier MoE schedules

Remove `cuda_graph` from shared branch rules. Set `stream='default'` for
branches or weight gradients with an async backward anchor. Replace
`recompute_ready_on` with `recompute_prefetch_on` and
`recompute_prefetch_phase='backward'` on the caller. Regenerate the compiled
package after changing its module-stream rules.
