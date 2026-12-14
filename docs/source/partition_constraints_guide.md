# Partition Constraints Guide

Nnscaler allows users to guide the parallelization strategy by specifying constraints. This is useful when you have specific knowledge about how certain operators should be partitioned or if you want to enforce specific behaviors like recomputation or pipeline stages.

There are two scenarios for providing constraints, they cannot be used at the same time:
1.  **Partition constraints in Autodist**: When using autodist, you can use **Autodist YAML Configuration** to define valid partition dimensions for specific operators.
2.  **Partition constraints in Function Policy**: You can provide a **Function Policy** that yields `OpPlan` objects to explicitly define the plan for operators. There are no auto search for partitioning except for your definition.

## Method 1: Partition constraints in Autodist

You can use a **Autodist YAML Configuration** file to specify which dimensions are allowed for partitioning for specific operators. This is often used to prevent Autodist from partitioning certain operators in ways that are known to be inefficient or problematic (e.g., forcing replication).

### Configuration Format

The configuration is a list of dictionaries, each describing a constraint rule.

```yaml
- allowed_partition_dims:
  - 0,0  # List of allowed (input_index, dim_index) pairs
  name: torch.sum
  parent_module: 'MoE' # Optional: Filter by parent module class name
  replica_allowed: false
```

### Fields

*   **`name`** (required): The fully qualified name or signature of the operator (e.g., `torch.sum`, `arch.ffn.ffn_func`).
*   **`allowed_partition_dims`** (required): A list of strings representing allowed partition strategies.
    *   Format: `"input_idx,dim_idx"`.
    *   Example: `"0,0"` means the operator can be partitioned along dimension 0 of input 0.
    *   If the list is empty, the operator might be forced to replicate (depending on `replica_allowed`).
*   **`parent_module`** (optional): If specified, the constraint only applies to operators that are children of a module with this class name. This is useful for targeting specific parts of the model (e.g., only `torch.sum` inside `MoE` layer).
*   **`replica_allowed`** (optional, default: `true`): Whether replication is a valid strategy. If `false`, Autodist *must* find a partition strategy from `allowed_partition_dims`.

### Example

Below is an example of a custom operator:

```yaml

# Constraint for a custom op
- allowed_partition_dims:
  - 0,0
  name: arch.all2all_moe.nnscaler_all2all_moe_gmm
  parent_module: 'MoE'
  replica_allowed: false

```

To use this file, pass its path to `AutoDistConfig`:

```python
cfg = AutoDistConfig(
    ...,
    partition_constraints_path='/path/to/constraints.yaml'
)
```


## Method 2: Partition constraints in Function Policy

For fine-grained control, you can provide a **Function Policy** (the `pas_policy` argument in `parallelize` or `pas_policy` argument in `TrainerArgs`). This function yields `OpPlan` objects which explicitly specify the partitioning strategy for specific nodes.

### Usage

Define a function `policy(graph, cfg)` that iterates over the graph nodes and yields `OpPlan` objects.

**Important Considerations:**
If you choose to manually partition operators (especially for complex communication patterns), you often need to define `OpPlan` for **all connected operators** that share the partition logic, this means:
1. you must define OpPlans for all ops you want to partition.
2. the default OpPlans is replicated  if you don't define `OpPlan` for ops.
3. The only exception is when you define `OpPlan.partition` to `auto`, which will try to partition the op based on its input partitions.

### `OpPlan` Parameters

The `OpPlan` class defines the strategy for a single operator.

```python
class OpPlan:
    def __init__(self, op, partition='auto', recompute_id=-1, offload_id=-1, stage_id=-1, ...):
        ...
```

*   **`op`**: The graph node (`IRFwOperation`) this plan applies to.
*   **`partition`**: define the partitioning strategy.
    *   `OpPartition(input=i, dim=d)`: Partition the operator based on the `d`-th dimension of its `i`-th input tensor.
    *   `'auto'` (default): Tries to follow the partition of its inputs. If no input is partitioned, it just replicate the operator.
    *   `None`: Force the operator to be replicated (no partitioning).
*   **`recompute_id`** (default: -1):
    *   Used to group operators for Recompute (Gradient Checkpointing).
    *   Operators with the same non-negative `recompute_id` will be grouped into a single recomputation block.
    *   These operators with the same `recompute_id` should be consecutive in the graph.
*   **`offload_id`** (default: -1):
    *   Used to group operators whose tensors saved for backward are offloaded to CPU.
    *   Operators with the same non-negative `offload_id` must be consecutive and belong to the same pipeline stage.
    *   `offload_id` and `recompute_id` cannot both be set on the same operator.
    *   Dense strided CUDA tensors are copied asynchronously to pinned CPU memory on a dedicated offload stream. Unsupported layouts remain on their original device. Within each context, tensors sharing a valid storage snapshot use one CPU copy and one prefetched GPU copy; their views retain their dtype, shape, strides and storage offset. The entire storage is transferred even if only a small view is saved.
    *   Backward raises an error if a saved tensor's version counter changed after it was saved, including changes through normal views sharing that counter. Saving the storage again after such an in-place update takes a fresh snapshot; earlier saves remain invalid. Multiple snapshots of the same storage can coexist in a batch. Writes through `.data` or storage aliases with independent version counters, such as those created by `set_()`, are unsupported: they can bypass snapshot invalidation and silently produce incorrect gradients.
    *   Each CPU-offload context forms one batch linked to the preceding live context in process-local forward order. On unpack, the runtime loads the demanded snapshot first and then follows the linked batches in reverse pack order. `ParallelModule` reads `CPU_OFFLOADING_PREFETCH_LEVEL` once when the module is constructed; it defaults to 2 when unset, prefetching the next two snapshots. Positive levels define a snapshot lookahead: 1 prefetches the next snapshot after the demanded snapshot, 2 prefetches the next two, and so on, continuing into preceding batches when necessary. Different versions of the same storage count as separate snapshots. Level 0 loads only on demand. Negative levels count whole batches instead: -1 prefetches the current batch, -2 covers the current and immediately preceding batches, and larger absolute values follow more preceding batches. Set `module.cpu_offloading_prefetch_level` after construction to override the value for that module instance.
    *   CPU-offload contexts must execute sequentially on one thread. Nested contexts and concurrent use from multiple threads are not supported.
*   **`stage_id`** (default: -1):
    *   Used for Pipeline Parallelism assignment.
    *   These operators with the same `stage_id` should be consecutive in the graph.
*   **`pre_hook` / `post_hook`**:
    *   Attach custom Python functions to observe an operator before or after it executes (see `OpPlan` for signatures).
    *   Hooks run under `torch.no_grad()` and are skipped during the backward replay of recompute regions, so each hook runs once per forward pass without affecting autograd. They must not mutate operator inputs/outputs or advance global RNG state.

### Pipeline auxiliary outputs

With an end-to-end pipeline function policy, only the first output (the loss) seeds
backward. Any other output is auxiliary: it is returned to the caller but does not
contribute to training. Auxiliary outputs are returned as detached tensors
(`requires_grad=False`), so the caller cannot backpropagate through them.
Inference-only graphs are left unchanged.

Instead of feeding zero gradients to backward, the policy detaches auxiliary values
in the compute graph while keeping every loss-dependent use differentiable:

- A returned activation is replaced by a detached view in the outputs only.
- An activation that a later stage consumes only for an auxiliary computation crosses
  that stage boundary as a detached view, and stays differentiable through its last
  loss-dependent stage. Returning the result through `.data` or `.detach()` is not
  enough, because the consuming stage would still declare an input gradient that its
  loss never produces.
- A shared parameter is not detached automatically. By default later stages receive
  a shared parameter as an activation, so using it only for an auxiliary value in a
  stage other than its first consumer stage is rejected at compile time: that stage
  would declare a gradient the loss never produces. Detach it at the use site
  instead, for example `F.linear(x, self.weight.detach())`.

For example, with `layers[i]` assigned to stage `i`:

```python
def forward(self, x):
    first = self.layers[0](x)       # stage 0
    hidden = self.layers[1](first)  # stage 1
    hidden = self.layers[2](hidden) # stage 2
    loss = hidden.square().sum()    # stage 2
    aux = self.aux(first)           # stage 2, not used by the loss
    return loss, aux.data
```

Stage 2 receives `first` from stage 0, and both `first` and `aux` require grad in the
traced graph, so stage 2 declares a gradient for `first` as part of its backward
interface. The loss never produces that gradient, and the training step would fail
with a missing gradient. The policy therefore detaches `first` after stage 1, where
its last loss-dependent use (`layers[1]`) ends, and feeds the detached view to
`self.aux`. The effect is the same as writing `aux = self.aux(first.detach())`.
BTW, if `aux` is returned without `.data`, the policy would additionally replace it by a detached view (equivalent to `return loss, aux.detach()`).

Inserted detaches follow the partition of their inputs and the recompute/offload
region at their position. Partitioned auxiliary values are returned as complete tensors.

Limitations:

- Custom (opaque) operators are handled conservatively: if any output reaches the
  loss, all of their input gradients are kept.
- Graph inputs (data samples) that require grad are not detached.
- Returning a parameter that no operator consumes raises an error at compile time,
  because its pipeline stage cannot be determined.
- A stage whose outputs are all auxiliary is not supported.

In eager PyTorch, a parameter used only by an auxiliary branch gets `grad=None`.
With the default `reducer_none_grad=False`, reducers materialize zero gradients
instead, so weight decay still updates such parameters. Set `reducer_none_grad=True`
and keep used and unused parameters in separate buckets to preserve the eager behavior.

### Pipeline configuration

For a policy that yields `OpPlan` objects, `fn` derives the logical stage count
from the consecutive `stage_id` values starting at 0, rather than from
`pas_config.pipeline_nstages`. Set `pas_config.pipeline_size` to choose the
number of physical pipeline device groups; it defaults to the logical stage
count. The group assignment and divisibility rules are the same as for
[`hybrid`](trainer.md#pas-policies). The old `pas_config.pp_size` key is not read.

Multiple logical stages require `use_end2end=True`, `pipeline_nmicros`, and a
compatible `pipeline_scheduler`. With only one logical stage, `pipeline_size`
must be 1.

### Example: Custom Partitioning and Recomputation

This example demonstrates how to:
1.  Use helper functions: `get_pas_ops` (filter for relevant ops), `get_layer_index` (extract layer ID from name), and `get_called_self_module_name` (identify sub-module names like `gate_proj`).
2.  Filter operations by the module class chain (e.g., targeting `FFNDropout`).
3.  Assign `recompute_id` and `stage_id` dynamically based on the model's layer index.
4.  Apply different partition strategies based on the specific module being called.

```python
from nnscaler.policies import OpPlan, OpPartition, get_layer_index, get_called_self_module_name, get_pas_ops
import torch

def custom_policy(graph):
    for node in get_pas_ops(graph):
        if FFNDropout not in node.module_class_chain: # work only on FFN module
            continue

        ffn_idx = get_layer_index(node.fqn)
        module_called = get_called_self_module_name(node.call_expr)

        if node.fn == torch.nn.functional.linear:
            if module_called in ['gate_proj', 'up_proj']:
                yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition=OpPartition(input=1, dim=0))
            else:
                # down_proj
                yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition=OpPartition(input=1, dim=1))
        else:
            # other ops
            yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition='auto')
```
