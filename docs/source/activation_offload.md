# CPU offload of saved activations

A parallelization policy can select the tensors autograd saves during a module invocation. NNScaler copies eligible CUDA storage to a pinned host pool during forward and restores it before backward consumes it. When a selected region is also checkpointed, the offload boundary surrounds the PyTorch checkpoint call. This moves the saved checkpoint inputs and lets PyTorch recompute the intermediate values.

```python
from nnscaler import ComputeConfig
from nnscaler.policies import apply_module_offload
from nnscaler.runtime.cpu_offloading import CPUOffloadConfig

config = ComputeConfig(
    plan_ngpus=4,
    runtime_ngpus=4,
    cpu_offload=CPUOffloadConfig(max_cpu_bytes=16 * 1024**3),
)

def policy(graph, cfg):
    apply_module_offload(graph, MyExpert)
    return existing_policy(graph, cfg)
```

Apply the module selector before partitioning. It accepts classes, unique short class names or fully qualified class names, and groups operations by traced module invocation. A custom policy can also use `IRGraph.offload(nodes)` or set `OpPlan.offload_id` on a contiguous group within one pipeline stage. For a checkpoint region, select the whole region. With a configurable policy, include the selector in `pas_config` so that changing it invalidates a cached plan.

`max_cpu_bytes` applies to the shared pinned pool in one rank process. Closing the last store releases its pinned buffers to the PyTorch allocator, which can retain them in its own cache. On an eight-rank node a 16 GiB limit per rank permits up to 128 GiB for these pools. Storages below `min_tensor_bytes`, views of model parameters and buffers, and storages that would exceed the host budget stay resident. `mark_activation_resident(tensor)` lets a caller exclude an additional storage that it keeps alive, such as a persistent weight cache. GPU bytes are released only after all other owners give up the storage.

`skip_first_microbatches=N` keeps microbatch IDs 0 through N−1 on the GPU in each selected pipeline stage, every step. It skips transfers, not training. The default is zero. Use it when those activations are consumed before the memory peak. Non-pipeline execution is unaffected.

Pipeline prefetch uses the rank's actual forward and backward schedule. `pipeline_prefetch_steps` sets the lookahead in local computation actions. `max_prefetch_bytes` limits speculative restores. Once the current scope is fully staged, backward can use freed capacity to retry the nearest blocked scope in the same window. Backward loads a value on demand if it was not prefetched. `copy_chunk_bytes` limits the size of each DMA submission. The optional `dma_native` backend batches submissions in a CUDA C++ extension and requires a CUDA build toolchain. Both directions use PyTorch DMA by default.

Set `max_offload_storage_bytes` to admit only backing storages at or below a byte limit. The default of zero allows any size. A small view into a large allocation is charged at the size of the whole storage. `min_tensor_bytes` applies to the logical tensor.

The pool counters distinguish H2D submission from device readiness. `schedule_prefetch_bytes` counts bytes actually restored by a scope prefetch request. Its subset `schedule_lookahead_bytes` counts submissions for which the pipeline cursor had at least one local compute action of lead. `demand_load_bytes` counts H2D issued directly by unpack. Other prefetches, including refills during the current backward, also contribute to `h2d_bytes`. These byte counts exclude GPU-resident reuse. Use CUDA events on the consumer stream to measure how long it waits for completion.

D2H throttling checks the outstanding queue at the start of each commit batch, before submitting its ready groups. A single batch can take outstanding work above `max_inflight_bytes`. `peak_queued_d2h_bytes` records the resulting high-water mark, and `commit_batch_bytes` can subdivide large forward submissions.

The store preserves strides, storage offsets and ordinary alias relationships. Saved values must stay immutable until their last consumer. A custom kernel that writes to a saved tensor must follow PyTorch's version-counter rules. A producer on a separate CUDA stream must publish its result to the stream that saves it. Unsupported layouts and views with lazy conjugate or negative metadata can stay resident.

With scope restores, `scope_restore_batch_bytes` bounds the target bytes sharing one H2D completion event. Earlier backward consumers can proceed when their prefix finishes. A single larger storage gets its own batch. The default of zero shares a fence across the whole admitted prefix. `max_prefetch_bytes` still limits total speculative device storage.

For a tensor whose lifetime your application owns, the same storage and transfer logic is available through an explicit handle. Dropping the original reference lets the saved storage leave the GPU once its copy completes.

```python
from nnscaler.runtime.cpu_offloading import ActivationStore

store = ActivationStore(config.cpu_offload, device=x.device)
with store.save(x) as saved:
    del x
    # Do work that is independent of this tensor.
    saved.prefetch()
    output = consume(saved.load())
store.close()
```

Use `activation_offload_pool_stats(model)` after training to inspect cumulative `d2h_bytes`, `h2d_bytes`, budget fallbacks, pinned pool capacity and live bytes. When assessing memory savings, compare forward/backward allocator peaks under the same training policy. An optimizer peak or an allocation still owned elsewhere can mask the effect of offloading.
