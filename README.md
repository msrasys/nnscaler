# NNScaler #167 runtime regression checks

The second review used `14af32ce928ef5ef1f34687df9ec6c5cb606a237` as the pre-fix revision. The reproductions use small synthetic graphs. CUDA checks ran on NVIDIA B200 with PyTorch `2.11.0a0+eb65b36914.nv26.02`.

| Case | Pre-fix behavior | Check after the fix |
| --- | --- | --- |
| `autograd.grad` requests only the second parameter | Both native and staged weight-gradient tests saw overwritten storage on a delayed caller read after allocator reuse. | The delayed reads returned the expected values, including ten repeats per path. |
| A native gradient arrives while a manual slice is incomplete | The ordinary gradient hook accepted the unfinished manual contribution in both tested modes. | The attempt raises before changing the bucket. The concurrency regression observes the synchronizing thread actually attempting to acquire the writer-held lock. |
| A saved-tensor unpack hook asynchronously restores a checkpoint input on the caller | Named-stream replay of `(2*x).square()` at `x = 3` read the sentinel, giving −152 instead of 24 at every one of 4,096 positions. | All gradients equal 24 exactly. The companion test without outer hooks still observes replay finishing before a delayed incoming gradient. |
| Ordinary named replay and caller-stream prefetch select the same checkpoint | The planner already refused conflicting streams. | A planner regression checks both rule orders and requires the conflict error. |
| First autograd node starts with sequence number zero | Disabling only the zero-priority handling made the generated-module test execute its wait before the last shared parameter hook. | The existing fresh-worker test observes the required order with the handling enabled. |

The targeted checkpoint, planner, code generation and priority run passed 33 tests. The accumulator and reducer targeted run passed 110 tests with one deselection. These results cover the operations in the table.

The tests can be rerun in a configured NNScaler checkout using these selectors.

```sh
python -m pytest -q \
  tests/runtime/test_weight_accumulator.py::test_autograd_grad_second_leaf_survives_caller_read \
  tests/runtime/test_reducer_contribution_guard.py::test_native_gradient_cannot_publish_incomplete_manual_slices \
  tests/runtime/test_reducer_contribution_guard.py::test_sync_closes_completed_submissions_and_rejects_late_manual_writes \
  tests/runtime/test_checkpoint_stream.py \
  tests/graph/test_checkpoint_stream_purity.py \
  tests/codegen/test_checkpoint_tail.py \
  tests/parallel_module/test_async_module_streams.py::test_generated_caller_branch_between_async_submission_and_wait
```

## Final revision and transport API

The runtime fixes were measured at `18a10d36`. The final PR revision `6860a027` also directly asserts the first node changed from 0 to 1 and a later node retained its own sequence number. All 403 focused CPU and CUDA tests passed. `AsyncTransport.register()` is the public anchor interface in module-stream protocol v2. Backend readiness and backward binding helpers are accessed through the runtime implementation. Older v1 adapters retain compatibility aliases for their registrar and result type.

A transport state is an opaque backend-owned reference. Its logical routing must be stable through every retained adjoint. A backend may reuse its private ordered scratch and must own a snapshot of mutable user inputs if needed. PyTorch saved-tensor hooks and tensor version checks do not apply to this reference. The package protocol checks the backend programming interface. Each generated rank separately checks whether the registered operator implements the recorded ABI and required backward capability.

## GPU trace of checkpoint input restoration

Download the [synthetic trace](traces/checkpoint-restoration.json.gz) and open it in [Perfetto](https://ui.perfetto.dev). One B200 ran the same 4,096-element input through each implementation. A saved-tensor unpack hook delayed a device-to-device copy on the caller stream. Both traces use the same delay and sentinel. The two backward passes appear consecutively in a single recording.

| Checkpoint implementation | GPU order observed | Gradient at every element |
| --- | --- | ---: |
| `14af32ce` | Replay finished reading the sentinel 101.743 ms before the restore write began. | −152 |
| `18a10d36` | Replay began reading 0.992 µs after the restore write completed. | 24 |

For `(2*x).square()` at `x = 3`, the derivative is 24. Select the fixed `cudaEventRecordWithFlags` and `cudaStreamWaitEvent` slices carrying event ID 12, instance 3, to inspect the new caller-to-replay dependency. The trace retains 12 actual GPU kernels, four device copies, 28 CUDA API calls and eight synthetic ranges. The delay reproduces the race and is not a training-performance measurement.
