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

`AsyncTransport` defines the backend interface for a differentiable asynchronous
operation. The forward submits work and returns `(outputs, state, wait)`. Its
adjoint takes `(state, *output_gradients)` and returns `(input_gradients, wait)`.
Both sets of values are tuples. `wait()` joins the work to the consuming stream;
`None` means the backend has already ordered it. Positional inputs identify the
autograd edges. Keyword options carry process groups, routing indices or other
metadata.

The binding keeps `state` by reference for every adjoint of the invocation,
including repeated backward with `retain_graph=True`. The backend owns the
state. Its meaning must remain fixed through the last adjoint. A handle may
contain private scratch if the backend orders all accesses and can reuse the
handle on each retained backward. Code receiving the handle may pass it back
to the backend but must leave its contents alone. State bypasses
`save_for_backward`, so PyTorch's saved-tensor hooks and in-place version
checks do not apply. A backend that needs a snapshot of mutable routing
metadata must own a copy. Model activations that require autograd's version
checks or offload hooks belong in a `Function`'s `save_for_backward` tensors.

```python
from nnscaler import AsyncTransport

transfer = AsyncTransport(submit_transfer, submit_adjoint)

def move(x, *, group):
    return transfer(x, group=group)

transfer.register(move, abi=1)
```

The runtime binds the inputs supplied at completion, schedules the adjoint,
and releases independent backward work before installing the result wait.
It guards submitted inputs and payloads until the join. Set `manages_lifetime=True`
when the backend already protects every input, output and opaque owner on its
private streams and the caller. A backend must drain any work it enqueued if
an error interrupts submission before it can return a completion event.

`AsyncTransport.register` is the public registration interface in protocol
version 2. Operators with model-specific routing preparation can supply
`submit=` and `complete=` adapters. The backward launch and wait primitives
belong to the runtime. `nnscaler.MODULE_STREAM_PROTOCOL_VERSION` lets client libraries select a
compatible NNScaler runtime before they register transports or construct
policies. Each generated rank separately records the async operators its
schedule uses, the required backward capability, and each operator's `abi`.
Loading the rank verifies those registrations. A forward-only placement
accepts either backward capability. Increment an operator's `abi` when its
contract with generated code changes. `MATCH` rejects a package
with incompatible registrations. `MOO` regenerates its schedule. A synchronous
fallback may call `runtime.backward.require_async_backend("backend name")`
to reject an active window that requires the asynchronous implementation.

With `stream='default'` and `launch_after`, the caller submits the backend
operation, runs the independent branch, then joins the result. The compiler
checks that the branch does not consume unfinished outputs. If the branch
raises, the runtime joins submitted work before releasing storage.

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

The training CLI reads JSON rules from `NNSCALER_MODULE_STREAMS`. In Python,
`ComputeConfig(1, 1, **ComputeConfig.stream_options_from_env())` opts into the
same launch settings. A plain `ComputeConfig` has fixed defaults. Resolved
rules and their compiler ABI are serialized in the compute configuration and
invalidate generated-code reuse when changed. Regenerate plans made with older
experimental launch modes. ZeRO 0/1 are supported.

`ComputeConfig.max_pending_backward_tasks` optionally bounds CPU submission of
complete scheduled CUDA backwards. The launcher's environment setting is
`NNSCALER_MAX_PENDING_BACKWARD_TASKS` (`0`, unlimited). A positive limit waits
for the oldest backward's caller-stream completion before submitting another.
This limits storage awaiting cross-stream reclamation without changing the
pipeline order or concurrency inside a backward. The setting is serialized in
the generated package and requires regeneration; split `use_fbw` tasks are not
supported. The corresponding runtime scope is `runtime.stream.cuda_task_queue`;
all side-stream work must be joined to its caller before leaving the scope.

## Backward and checkpoint readiness

With `stream='default'` and `launch_after`, set `overlap_backward=True` to
schedule the independent backward after the async backend submits. The runtime records input readiness immediately before it invokes the
transport adjoint.

`backward_on` can select a later anchor independently of forward placement.
The compiler retains the required graph edges. The private wait node uses
priority zero. If a node inside the selected branch already has priority zero
on a fresh autograd thread, its priority becomes one so its work precedes the
wait. The anchor must remain on the caller stream and follow all selected
forward chunks.

At the input boundary the runtime releases independent backward work, joins the
result event, and publishes gradients to their consumers. Each invocation and
autograd task owns its gradients. The backend protects its private-stream
storage until completion.

```python
ModuleStreamRule('*.mlp', stream='experts', recompute_only=True)
```

A recompute-only rule keeps the original forward placement and selects the
stream for a complete non-reentrant checkpoint replay. Each backward consumer
waits for the reconstructed tensors and protects their storage lifetime.
When outer saved-tensor hooks restore checkpoint inputs, the replay stream
also waits for the caller's restoration work. Ordinary replay starts as soon
as its forward dependencies are ready.
For backward overlap with async communication, use a caller-stream prefetch
rule. It can reuse a registered checkpoint tail with `recompute_saved_state=True`.

## Checkpoint prefetch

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

The transport binding opens the backward prefetch window as soon as the adjoint
has submitted its work. A checkpoint and independent backward branch can share
one launch point.

## Runtime branch API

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

Declare an operator that manages internal streams with
`ComputeConfig(..., multi_stream_ops=('my_backend.operator',))` or
`NNSCALER_MULTI_STREAM_OPS`. This enables scheduled lifetime protection on all
pipeline ranks and codegen workers. The operator still owns its CUDA ordering
and must join its forward work before the next microbatch uses the caller.

Explicit module/checkpoint scopes manage their own cross-stream lifetimes and
do not enable whole-plan `track_stream` processing. Unmanaged internal streams
and explicit scheduler streams keep the conservative executor protection.

## Cooperative weight gradients

A weight-gradient rule can select a single operator within the same module
whose checkpoint is selected for replay.

```python
ModuleStreamRule(
    '*.expert', operators='*.expert_ffn',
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
async operator with a transport adjoint.

Each backward task stages dW contributions in private buffers. Autograd
publishes the completed contribution to the parameter after its callbacks
succeed. Retained graphs, partial gradient requests, tensor hooks and reducers
use the same native publication path. Earlier policies and generated packages
with `accumulate_weight_grads` or `direct_parameter_grads` still load.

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
