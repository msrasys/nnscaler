# Declarative YAML Policy

The declarative YAML policy lets you specify key parallelization constraints—pipeline stages, sparse tensor-parallel anchors, and memory optimizations (recomputation and saved-tensor CPU offload)—in YAML and compile them into `OpPlan` objects for `nnscaler.policies.fn`.

Unlike AutoDist, the YAML policy requires no GPU profiling and does not search over an unconstrained space. You anchor only the critical operators; remaining operators are completed automatically via bidirectional static propagation.

## Quick Start

### Option 1: Pass `from_yaml` directly to `parallelize`

```python
from nnscaler.parallel import ComputeConfig, parallelize
from nnscaler.policies import from_yaml

policy = from_yaml("plan.yaml")
parallelize(
    model,
    dummy_inputs,
    policy,
    ComputeConfig(plan_ngpus=4, runtime_ngpus=4, use_end2end=True, pas_config={
        "pipeline_size": 2,
        "pipeline_nmicros": 4,
        "pipeline_scheduler": "1f1b",
    }),
)
```

### Option 2: Use the predefined `'yaml'` policy name

```python
cfg = ComputeConfig(
    plan_ngpus=4,
    runtime_ngpus=4,
    use_end2end=True,
    pas_config={
        "plan_path": "plan.yaml",   # or inline dict under "plan"
        "pipeline_size": 2,
        "pipeline_nmicros": 4,
        "pipeline_scheduler": "1f1b",
        "explain": True,
    },
)
parallelize(model, dummy_inputs, "yaml", cfg)
```

## Schema Reference

Top-level keys:

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | `int` | `1` | Schema version (must be `1`). |
| `extends` | `str \| list[str]` | `None` | Base YAML file(s) to inherit from (resolved relative to the current file). |
| `pipeline` | `dict` | `None` | Pipeline / virtual pipeline stage assignment. |
| `tensor` | `dict` | `None` | Tensor-parallel anchor rules and bidirectional completion settings. |
| `memory` | `list[dict]` | `[]` | Recompute and saved-tensor CPU offload rules. |
| `preserve_hooks` | `bool` | `True` | Forward pre-existing `pre_hook`, `post_hook`, and `hook_meta` on IR nodes into generated `OpPlan`s. |
| `explain` | `bool` | `False` | Log a plan summary (rule hit counts, stage sizes, completion sources, redistribution edges, memory groups). |

### Inheritance (`extends`)

When `extends` is set, base files are loaded in order and merged with the child spec:

- `pipeline`: child replaces parent.
- `tensor`: scalar options are overridden by child; `rules` are appended (`parent.rules + child.rules`, so later child rules override parent rules).
- `memory`: rules are appended (`parent.memory + child.memory`).
- Cyclic inheritance raises `ValueError`.

### Node Selectors (`match`)

Every `match` block selects forward IR operators (`IRFwOperation`). All keys inside a single `match` block are combined with **AND**. Unknown keys raise `ValueError`.

| Key | Type | Matching Semantics |
| --- | --- | --- |
| `module_type` | `str \| list[str]` | Matches class names in `node.module_stack`. Short names (e.g., `Block`) require exact `__name__` equality; dotted names match `module.qualname`. |
| `include_subclass` | `bool` | Default `False`. When `True`, `module_type` also matches subclasses via `__mro__` / `issubclass`. |
| `module_path` | `str \| list[str]` | Dot-segmented glob against FQNs in `node.module_stack` (`*` within one segment, `**` across segments). Plain strings require exact match. |
| `signature` | `str \| list[str]` | Wildcard match (`*`, `?`) against `node.signature`. Plain strings require exact match. |
| `input_param` | `dict \| list[dict]` | `{input: int, name: str}`: requires `node.input(input)` to be a parameter (`is_param()`) whose name matches dot-segmented glob `name`. |
| `calls` | `int \| str \| list` | Selects relative invocation indices among matched module calls (separated by `module_call_stack`). Supports negative indices (`-1`), Python slices (`"0:12"`, `"::2"`), inclusive ranges (`"0..11"`), and percentages (`"50%"`, `"0%:50%"`). |
| `stages` | `int \| str \| list` | Logical `stage_id` filter (available after pipeline assignment, e.g., `[0, 1]`, `"0..3"`). |
| `any_of` | `list[selector]` | **OR** combination of sub-selectors. |
| `exclude` | `selector \| list[selector]` | Excludes nodes matching any sub-selector. |

### Pipeline (`pipeline`)

Specify either `counts` (with `unit`) or `boundaries`:

```yaml
pipeline:
  unit: { module_type: Block }
  # 1D list for flat PP, or 2D chunk list for VPP (interleaved 1F1B):
  counts:
    - [3, 3, 3]
    - [3, 3, 3]
  non_unit:
    between: follow_prev   # 'follow_prev' (default) | 'follow_next'
    tail: last_stage       # 'last_stage' (default) | 'follow_prev'
  check:
    shared_module_same_rank: true
```

- `counts`: matched module invocations of `unit` are distributed consecutively across stages. Stage 0 may hold only preamble ops and the last stage may hold only tail ops, while intermediate stages must be non-empty.
- `boundaries`: list of selectors; the first matched operator of each selector starts a new stage.
- `check.shared_module_same_rank`: verifies that repeated invocations of the same module instance (e.g., universal loops) land on the same physical rank (`stage_id % pipeline_size`).

### Tensor Parallelism (`tensor`)

```yaml
tensor:
  propagate: bidirectional_min_comm  # 'bidirectional_min_comm' (default) | 'none'
  intra_stage_only: true             # default true
  skip_dynamic_dims: true            # default true
  strict: true                       # default true (error if a rule matches 0 ops)
  rules:
    - match: { input_param: { input: 1, name: "**.down_proj.weight" } }
      partition: [1, 1]              # or { input: 1, dim: 1 }
    - match: { module_type: MoELoss }
      partition: replica
      optional: true
```

- Rules are applied in order; later rules override earlier rules on the same operator.
- Each rule specifies either `partition` (`[input, dim]`, `{input, dim}`, or `replica`) or `allowed` (non-empty list of allowed candidates).
- When `propagate: bidirectional_min_comm` is enabled:
  1. Candidate layouts are inferred statically from `IRDimops` annotations via `algorithm('dim').infer`.
  2. Pass 1 propagates zero-cost layouts bidirectionally (both producer-to-consumer and consumer-to-producer) from explicit anchors, crossing `view`/`reshape` transforms accurately without conflating residual dimensions.
  3. Pass 2 resolves remaining reachable nodes by minimizing static tensor-byte redistribution cost.
  4. Nodes disconnected from all anchors default to `replica`.

### Memory (`memory`)

```yaml
memory:
  - match: { module_type: Attention, calls: "0:12" }
    mode: recompute                  # 'recompute' | 'offload' | 'none'
    group_by: module_call            # 'module_call' (default) | 'rule' | 'stage'
    skip_hooked: true                # default true
    allow_hooks: ["softmax_lse_printer"]
  - match: { module_type: FeedForwardNetwork, stages: [0, 1] }
    mode: offload
```

- Rules are applied in order (`mode: none` clears a previous assignment).
- Contiguous groups are split automatically at stage and group-key boundaries to satisfy `policies.fn` invariants (contiguous, intra-stage, and mutually exclusive between `recompute` and `offload`).
- `mode: offload` configures saved-for-backward activation CPU offload (`OpPlan.offload_id`).
- For `mode: recompute` with `skip_hooked: true`, operators carrying hooks are skipped unless every attached hook either sets `hook.allow_recompute = True` or matches `allow_hooks` (by short name or full qualified name glob).

## Examples

### Megatron FFN with a Single Anchor

```yaml
version: 1
tensor:
  rules:
    - match: { input_param: { input: 1, name: "**.down_proj.weight" } }
      partition: [1, 1]
```

Setting only `down_proj` to row-parallel (`[1, 1]`) automatically infers column-parallel (`[1, 0]`) for `gate_proj` and `up_proj`, and hidden-dim sharding for intermediate elementwise ops.

### Hybrid PP + TP + Recompute + CPU Offload

```yaml
version: 1
pipeline:
  unit: { module_type: TransformerLayer }
  counts: [4, 4]
tensor:
  rules:
    - match: { input_param: { input: 1, name: "**.down_proj.weight" } }
      partition: [1, 1]
memory:
  - match: { module_type: TransformerLayer, calls: "0:4" }
    mode: recompute
  - match: { module_type: TransformerLayer, calls: "4:8" }
    mode: offload
explain: true
```

## Limitations

- Inherits `OpPlan` and `policies.fn` constraints: every pipeline stage uses the same number of devices (`plan_ngpus // pipeline_size`), and each operator is either replicated or partitioned along a single dimension across all TP devices in its stage.
- Only `IRDimops` operators can be partitioned; non-`IRDimops` operators remain replicated.
- When using `pas_policy='yaml'` with `pas_config['plan_path']` and `reuse='match'`, modifying the external YAML file without changing the path does not automatically invalidate cached generated code; pass the parsed dict via `pas_config['plan']` or use `reuse='override'` when iterating on a YAML file.
