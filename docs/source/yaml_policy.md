# YAML Policy

A YAML policy describes a parallel plan declaratively:
which operators go to which pipeline stage, how operators are partitioned over the devices of a stage,
and which operators are recomputed or have their saved activations offloaded to CPU.
Partitions are mostly derived: you name a dimension to split, such as the sequence dimension,
and every operator that carries that dimension is split along it.
It is compiled into `OpPlan`s for `nnscaler.policies.fn`,
so it supports everything an `OpPlan` policy supports and needs no profiling.

## Usage

Use the predefined `'yaml'` policy with `pas_config['spec']` (a file path or an inline dict),
or pass a `.yaml` / `.yml` policy file directly as `pas_policy`:

```python
from nnscaler.parallel import ComputeConfig, parallelize

# Predefined 'yaml' policy with pas_config['spec'] (path or inline dict):
parallelize(
    model, dummy_inputs, 'yaml',
    ComputeConfig(plan_ngpus=4, runtime_ngpus=4, use_end2end=True, pas_config={
        'spec': 'policy.yaml',   # or load_spec('policy.yaml') / an inline dict
        'pipeline_size': 2,
        'pipeline_nmicros': 4,
        'pipeline_scheduler': '1f1b_interleaved',
    }),
)

# Direct YAML file path (or PathLike):
# Note: when calling parallelize() directly with a file path, editing the file does not
# automatically invalidate reuse='match'; pass load_spec('policy.yaml') in pas_config['spec']
# or use reuse='override' while iterating.
parallelize(
    model, dummy_inputs, 'policy.yaml',
    ComputeConfig(plan_ngpus=4, runtime_ngpus=4, use_end2end=True, pas_config={
        'pipeline_size': 2,
        'pipeline_nmicros': 4,
        'pipeline_scheduler': '1f1b_interleaved',
    }),
)
```

The same works in a CLI trainer config — pass a `.yaml` / `.yml` file directly to `pas_policy` (also via `--pas_policy policy.yaml`),
or use `pas_policy: yaml` with `pas_config.spec` for an inline dict (relative paths are resolved against the current working directory):

```yaml
pas_policy: policy.yaml
```

```yaml
pas_policy: yaml
compute_config:
  pas_config:
    spec:
      pipeline:
        unit: {module_type: TransformerLayer}
        counts: [4, 4]
      partition:
        propagate:
          - {name: seq, seed: {module_type: torch.nn.Embedding}, output: 0, dim: 1}
```

To build a policy in code, e.g. to extend a policy file with values computed at run time,
call `from_yaml` with a file path or a dict, and use the result as a policy function
(`policies.fn(graph, cfg, spec)` also accepts a dict or YAML file path directly):

```python
from nnscaler.policies import from_yaml

def my_policy(graph, cfg):
    counts = ...  # computed from cfg
    return from_yaml({'extends': '/path/to/policy.yaml', 'pipeline': {'counts': counts}})(graph, cfg)
```

In the CLI (`Trainer` / `MixedModule`), `resolve_compute_config` expands `pas_config['spec']`
(including all `extends` bases) into a plain dict before checking cache reuse,
so editing the policy file or any of its bases invalidates cached code automatically
(`reuse='moo'` / `'graph'` regenerates code without re-tracing, and `reuse='match'` raises a mismatch error).
When calling `parallelize` directly with a file path in `pas_config['spec']`,
pass `load_spec('policy.yaml')` if you want edits to the file to invalidate `reuse='match'`,
or use `reuse='override'` while iterating.

## Example

```yaml
version: 1

pipeline:
  unit: {module_type: TransformerLayer}   # one unit = one call of a TransformerLayer
  counts:                            # VPP: one row per pass over the pipeline ranks, one count per rank
    - [3, 3]
    - [3, 2]

partition:                           # decided in this order for each op:
  rules:                             # 1. exceptions, the first matching rule wins
    - {match: {module_type: LossModule}, partition: replica}
  propagate:                         # 2. else split along the sequence dim of the embedding output
    - {name: seq, seed: {module_type: torch.nn.Embedding}, output: 0, dim: 1}
  default: auto                      # 3. else follow the inputs

memory:
  rules:                             # the first matching rule wins
    - {match: {module_type: Attention, stages: 0}, mode: none}
    - {match: {module_type: TransformerLayer, stages: "0:2"}, mode: recompute}
    - {match: {module_type: TransformerLayer}, mode: offload}
```

## Schema

Every key of a policy, with its default; the sections below explain them.
All keys are optional unless marked required.

```yaml
version: 1                       # schema version, must be 1
extends: base.yaml               # base policy file, or a list of them (see Composing Policies)
strict: false                    # error on a rule or propagation that covers no operator
explain: false                   # log a summary of the plan

pipeline:                        # omit for a single stage
  unit: <module selector>        # required: the module calls to place
  counts: [4, 4]                 # required: units per stage, or rows of them, one per pass over the ranks
  colocate_repeated_calls: true  # repeated calls of a module must run on one pipeline rank

partition:                       # each operator takes the first of these that covers it:
  rules:                         # 1. the first matching rule
    - match: <selector>          # required: the operators of the rule
      partition: [0, 0]          # required: [input, dim] | {input: i, dim: d} | {output: o, dim: d} | replica | auto
      when: {key: value}         # pas_config conditions; all must hold
  propagate:                     # 2. else the first propagated dimension the operator has and can be split along
    - name: seq                  # name in explain and strict messages (default: partition.propagate[i])
      seed: <selector>           # required: the operators whose tensor dimension is the one to split
      output: 0                  # required, exactly one of input / output: tensor index (>= 0)
      dim: 0                     # required: dimension of that tensor (negative counts from the end)
      match: <region selector>   # optional: restrict this propagation to operators in the matched regions
  default: auto                  # 3. else auto | replica

memory:
  rules:                         # first match wins
    - match: <region selector>   # required
      mode: recompute            # recompute | offload | none
      when: {key: value}

hook:
  rules:                         # first match wins
    - match: <selector>          # required
      pre: my.mod.pre_hook       # optional: dotted callable path, callable, or null (at least one of pre/post)
      post: my.mod.post_hook     # optional: dotted callable path, callable, or null
      meta: {tag: attn}          # optional: repr-able metadata passed to the hook
      when: {key: value}

# <module selector>: selects module calls; a mapping of these keys, all of which must hold
module_type: Block               # class name(s): short name or dotted path; subclasses match too
module_path: "layers.*"          # glob(s) over module fully qualified names
exclude: <module selector>       # module selector(s) whose calls are removed
# (module_type or module_path is required)

# <region selector>: selects regions (module calls or region blocks); the module selector keys, plus these
region: moe_body                 # glob(s) over names of nnscaler.region blocks
runs: 1                          # index / slice / list over the runs of each module instance or region
stages: -1                       # index / slice / list over pipeline stages
exclude: <region selector>       # region selector(s) whose regions are removed
# (module_type, module_path or region is required)

# <selector>: selects operators; the region selector keys, plus these
signature: "*linear*"            # glob(s) over operator signatures
param: "*.weight"                # glob(s) over names of consumed parameters
comment: "*out = h + r*"         # glob(s) over operator comments (source location / code line)
exclude: <selector>              # selector(s) whose operators are removed
```

## Selecting Operators

A selector is a mapping of the keys below.
All given keys must hold (AND).
Every key also takes a list, which matches if any of its items matches (OR).

There are three kinds of selectors, each a subset of the next:

| Kind | Selects | Keys | Used by |
| --- | --- | --- | --- |
| module selector | module calls | `module_type`, `module_path`, `exclude`; one of `module_type` / `module_path` is required | `pipeline.unit` |
| region selector | regions: module calls, or runs of `nnscaler.region` blocks (see Marking Regions) | the module selector keys, plus `region`, `runs`, `stages`; one of `module_type` / `module_path` / `region` is required | the `match` of a memory rule or a `propagate` entry |
| selector | operators | the region selector keys, plus `signature`, `param`, `comment` | the `match` of a partition/hook rule, the `seed` of a `propagate` entry |

A module selector and a region selector always take whole module calls or region runs,
so a pipeline unit or a recompute group never splits a call;
a selector may take single operators.
A region selector without `region` selects module calls,
with `region` it selects the runs of those blocks.
With both module keys and `region`, it selects the operators that are inside the selected modules and inside the regions,
whichever of the two encloses the other:
`{module_type: MoE, region: moe_body}` selects the `moe_body` block in every `MoE`,
and a region that calls several modules gives one run per module instance.
`runs` then numbers the runs of the region in each module instance.
The `exclude` of a selector takes selectors of the same kind.
All of them also select operators: the operators of the selected calls or runs.
A key is available from the kind given in the table below, and in every larger kind.

| Key | Value | Available from | Matches operators |
| --- | --- | --- | --- |
| `module_type` | class name, or a list | module selector | inside a module of this class or a subclass of it (like `isinstance`), at any depth. A dotted name (`torch.nn.Embedding`) is imported and compared by identity; a name that cannot be imported is an error. A short name (`Embedding`) compares the `__name__` of the module class and of its bases, so it also matches subclasses, and classes of the same name in other packages: prefer dotted names. |
| `module_path` | glob, or a list | module selector | inside a module whose fully qualified name matches, e.g. `layers.1*`. |
| `region` | glob, or a list | region selector | inside a run of an `nnscaler.region` block of this name (see Marking Regions), at any depth. |
| `signature` | glob, or a list | selector | whose signature matches, e.g. `torch.nn.functional.linear` or `"*attn_func*"`. |
| `param` | glob, or a list | selector | that consume a parameter whose name matches, e.g. `"*.down_proj.weight"`. |
| `comment` | glob, or a list | selector | whose IR `comment` (typically its traced source location and code line) matches, e.g. `"*out = h + r*"`. |
| `runs` | index or slice, or a list | region selector | in these runs of each module instance selected by `module_type` / `module_path` (a run is a call), or of each region (see below); a list takes the union. |
| `stages` | index or slice, or a list | region selector | assigned to these pipeline stages (see below); a list takes the union. |
| `exclude` | selector, or a list | module selector | not matched by any of these selectors. |

To match a class but not its subclasses, exclude them, e.g. `{module_type: MoELoss, exclude: {module_type: PipelineMoELoss}}`.
For an OR across keys, e.g. operators inside `Attention` or with a `linear` signature,
write one rule for each.

`exclude` takes full selectors, so an `exclude` may have its own `exclude`:
`{A, exclude: {B, exclude: {C}}}` selects A minus (B minus C),
e.g. `{module_type: Block, exclude: {module_type: Attention, exclude: {signature: "*linear*"}}}`
selects the Block operators outside `Attention`, plus the linears inside it.
Each selector in `exclude` is evaluated over the whole graph,
so its `runs` and `stages` count its own matches, not those of the enclosing selector.
Rules are often easier to read than nested `exclude`, since the first matching rule wins.

Globs use `fnmatch` syntax, so `*` also matches dots.

`runs` and `stages` take an index, a slice string `"start:stop[:step]"` or a list of them.
They work as Python indexes and slices: negative indices count from the end (`-1` is the last run or stage).
Out-of-range integer indices raise an error for `stages`, while slices in `stages` and out-of-range indices/slices in `runs` select nothing.

A run is one call of the outermost module matched by `module_type` / `module_path`,
or one run of a region block matched by `region`.
`runs` numbers the runs of each module instance (or region) separately, in forward order,
and needs `module_type`, `module_path` or `region`; it has nothing to do with operators called several times.
A layer that universal loops call three times has runs 0, 1 and 2, the loop iterations,
so `{module_type: Block, runs: 0}` selects the first loop of every looped layer,
and every other layer, which only has run 0.
To select layers by position instead, use `module_path` (layer names) or `stages`.
`runs` counts the runs that contain operators matched by the other keys, before `stages` and `exclude` apply.

## Marking Regions

`nnscaler.region(name)` marks the operators of a block of code in the model, so a policy can select them:

```python
class MoE(nn.Module):
    def forward(self, x):
        probs, routing = self.route(x)
        with nnscaler.region('moe_body'):
            return self.experts(x, probs, routing)
```

```yaml
memory:
  rules:
    - {match: {module_type: MoE, region: moe_body}, mode: recompute}   # recompute the experts, not the routing
```

Every run of the block is one call of the region,
so in a loop, or in a module that runs several times, each run forms its own recompute group,
and `runs` numbers them.
The operators of a run may belong to different modules.
Regions can be nested, and a region name only needs to be unique together with the modules around it.
`nnscaler.region` is not traced as an operator and does nothing outside tracing.

The region of an operator is recorded when the model is traced.
Operators that nnScaler adds later (e.g. for communication) are handled by nnScaler,
but a policy that inserts operators into the graph before the YAML policy
should copy the region with `IRGraph.copy_node_meta_info(source, new_node)`.

## Pipeline

```yaml
pipeline:
  unit: {module_type: Block}
  counts: [4, 4, 4]            # flat: units per stage
  # counts: [[2, 2, 2], [2, 2, 2]]   # VPP: each row is one pass over the pipeline ranks
  colocate_repeated_calls: true      # the default
```

`unit` is a module selector (see Selecting Operators) for the module calls that a pipeline is cut into: every call it matches is one unit,
so the repeated calls of a shared module are separate units, and a unit is never split across stages.
It can match several module types,
e.g. `{module_type: [DenseBlock, MoEBlock]}` for a model that mixes them, or `{module_path: "layers.*"}`.
When matched modules are nested, the outermost one makes the unit.

`counts` places the units in forward order: the first `counts[0]` units go to stage 0, the next `counts[1]` to stage 1,
and so on, so the counts must add up to the number of units.
Stage `s` runs on pipeline rank `s % pas_config['pipeline_size']`
(`pipeline_size` defaults to the number of stages, i.e. one rank per stage).
With fewer ranks than stages (virtual pipeline stages), the forward pass goes over the ranks several times.
The two-dimensional form writes one row per pass and one column per rank:

```
counts: [[3, 3], [2, 2]]      pipeline_size: 2

           rank 0          rank 1
pass 1:    stage 0: u0-u2  stage 1: u3-u5
pass 2:    stage 2: u6-u7  stage 3: u8-u9
```

It is the same as `counts: [3, 3, 2, 2]`, and also checks that each row has `pipeline_size` counts.
A layer that runs once per pass, as in universal loops, keeps its rank as long as it is in the same column of every row.
The other operators are placed by position:

- operators before the first unit go to the first stage;
- operators between two units go to the stage of the previous unit;
- operators after the last unit go to the last stage.

So the first or the last stage may contain no unit at all, e.g. only the embedding or only the loss,
but every intermediate stage needs at least one unit.
The two-dimensional form needs `pas_config['pipeline_size']` equal to the row length.
Without `pipeline`, all operators are in one stage.

A module called several times, such as a layer shared by universal loops, holds one set of parameters.
`colocate_repeated_calls` (`true` by default) requires all its calls to run on the same pipeline rank (`stage % pipeline_size`),
so that the parameters stay on that rank.
With `false`, calls may run on different ranks;
the parameters are then kept by the first stage that uses them and sent to the other stages, with their gradients sent back.
Without virtual stages (one stage per rank), repeated calls of a module in different stages are on different ranks,
so such a pipeline needs `false`.

## Partition

```yaml
partition:
  rules:              # 1. exceptions
    - {match: {module_type: LossModule}, partition: replica}
  propagate:          # 2. derived partitions
    - {name: seq, seed: {module_type: torch.nn.Embedding}, output: 0, dim: 1}
  default: auto       # 3. the rest: auto | replica
```

Each operator takes the first of these that covers it:

1. the first rule that matches it (a rule with `partition: auto` exempts the operator from `propagate`);
2. else the first propagated dimension that it has and that can be split, in the order of the `propagate` entries;
3. else `default`.

The order of the keys in the file does not matter.
The partition always spans all devices of the operator's stage (`plan_ngpus // pipeline_size`).
With a single device per stage every operator is replicated, and `propagate` seeds are not used.

### Propagation

Each `propagate` entry names a dimension to split by a seed, and the split propagates from it:
`seed` is a selector, so it selects operators, and the entry takes
the tensor dimension `dim` of their input or output `input` / `output`.
In `{name: seq, seed: {module_type: torch.nn.Embedding}, output: 0, dim: 1}`,
`module_type` selects the operators that run inside an `nn.Embedding`, i.e. the embedding lookup,
and the dimension is dimension 1 of its output, the sequence for `[batch, seq]` token ids.
A module is usually easier to name than the signature of the operator inside it,
and it selects the embedding of every `nn.Embedding` in the model at once.
Every operator with an input dimension that is the same dimension as a seed dimension
is split along it, if that dimension can be split over the devices of the stage.
Two dimensions are the same when the operator annotations require them to have the same length,
e.g. `l` in `l h, h d -> l d`,
or when one is computed from the other's size (e.g. `torch.arange(x.size(0))`);
nnScaler tracks this through the graph as the value track of each tensor dimension.
So one seed on the sequence dimension of the hidden states splits attention, norms, linears and the loss along it
(sequence or context parallelism),
and one seed on the intermediate dimension of a bias-free MLP splits it Megatron style:

```yaml
propagate:
  - {name: mlp, seed: {param: "*.up_proj.weight"}, input: 1, dim: 0}   # gate/up column parallel, down row parallel
```

A split along a reduced dimension (`+` in the annotation, e.g. the hidden dimension of `down_proj`)
leaves partial values that nnScaler reduces where they are used.

Only operators with dimension annotations are split, and only along dimensions the annotation allows to split:
`F.linear` with a bias, for example, annotates its input dimension as not splittable,
so a biased `down_proj` is not split along it.
A dimension also stops where an annotation does not keep it,
e.g. when a reshape merges it with another dimension, or at an operator annotated with `?` or `/` for it:
the following operators get a new dimension.
Write rules for such operators, and another `propagate` entry seeded after them if the following operators should be split too.
`explain: true` lists the operators that consume a propagated dimension but are not split along it.

With several `propagate` entries, an operator uses the first entry it has a dimension of.
An entry may also set `match`, a region selector, to restrict splitting to the operators inside those module calls or regions
(for example `match: {module_type: Block, stages: "0:2"}` or `match: {region: moe_body}`).
The `seed` is still resolved over the whole graph, so a seed outside `match` (such as an embedding output) can drive splitting inside `match`.
Operators outside `match` are unaffected by that entry and are not reported under `not split despite a propagated dim`.
`name` labels an entry in `explain` and `strict` messages; names must be unique.
A seed should select only operators that have the dimension:
the dimensions of all selected operators are split.
If the module runs several operators, narrow the seed to one of them, e.g.
`{seed: {module_type: MyEmbedding, signature: "*embedding"}, output: 0, dim: 1}`.

### Rules

Each rule selects its operators with `match`, a selector, and sets `partition` to one of:

- `[input, dim]` or `{input: i, dim: d}`: split the operator along dimension `dim` of its input `input`;
- `{output: o, dim: d}`: split the operator along dimension `dim` of its output `output`,
  e.g. for an operator whose inputs do not have that dimension;
- `replica`: replicate the operator;
- `auto`: let `policies.fn` follow the partition of the operator's inputs,
  or replicate the operator if it cannot be split that way; this also exempts it from `propagate`.

Only dimension operators can be split along a dimension,
so a rule that splits operators raises an error if its `match` also selects other operators, e.g. `size` or `getitem`.
Narrow it with `signature`, e.g. `{module_type: Attention, signature: "*linear"}`.

`default` decides the operators that neither a rule nor a propagated dimension covers:
`auto` (the default) follows the partition of their inputs, or replicates an operator that cannot be split that way,
and `replica` replicates them.

## Memory

```yaml
memory:
  rules:
    - {match: {module_type: Attention}, mode: recompute}
    - {match: {module_type: MoEExpert}, mode: offload}
```

Each rule selects its operators with `match`, a region selector:
it recomputes or offloads whole module calls or region runs, never part of a call by operator signature.
To recompute part of a module, mark that part as a region.
`mode` is `recompute` (the default), `offload` (saved activations are offloaded to CPU) or `none` (excludes the operators from later rules).
Each run that a rule selects (a module call or a region run) is one recompute or offload group.
A group must be a contiguous sequence of operators in one stage,
so a run is split into several groups at stage boundaries,
and around the operators of the run that the rule does not take,
e.g. those taken by an earlier rule (including `mode: none`) or removed by `exclude`.
For a larger group, select an enclosing module, or mark the code as one region.

The `pre_hook`, `post_hook` and `hook_meta` that a wrapping policy sets on an operator are kept in its `OpPlan`,
and operators with hooks are recomputed like any other:
hooks run under `torch.no_grad()` and are skipped during the backward replay of a recompute group,
so each hook runs once per forward pass without altering autograd saved tensors.
Hooks must therefore only observe the operator, e.g. record statistics,
without mutating its inputs/outputs or advancing global RNG state (as replay does not fork RNG around hooks).

## Hook

```yaml
hook:
  rules:
    - match: {module_type: Attention, signature: "*attn*"}
      post: my_pkg.hooks.softmax_lse_printer
      meta: {tag: attn}
    - match: {module_path: "layers.0", signature: "*linear*"}
      pre: my_pkg.hooks.input_printer
      when: {debug_hooks: true}
```

Each rule selects its operators with `match` (an operator selector) and sets at least one of `pre` or `post`
(and optionally `meta` and `when`).
First matching rule wins.
A hook value must be a module-level function given as a dotted callable path (imported via `load_type`), a Python callable (when passing a dict to `from_yaml`), or `null`; class methods, lambdas, local functions, and `functools.partial` are rejected.
A winning rule replaces `(pre_hook, post_hook, hook_meta)` as a whole (omitted fields default to `None`, logging a warning if the operator already had a hook configured).
Operators not matched by any hook rule keep whatever hook or metadata was already attached to them.
All hooks run under `torch.no_grad()` and are skipped during backward recompute replay.

## Conditional Rules

A partition, memory or hook rule may have `when`, a mapping of `pas_config` keys to values;
the rule is ignored unless every key has that value.
With a boolean value, a missing key counts as `false`.

```yaml
- {match: {signature: "*embedding"}, when: {tie_embeddings: true}, partition: replica}
```

## Composing Policies

`extends` names base policy files, relative to the extending file
(to the working directory for a policy given as a dict):

```yaml
extends: base.yaml
pipeline:
  counts: [[3, 3, 3], [3, 4, 2]]
```

The extending policy is merged over its bases, section by section (an empty section keeps the base one):
keys of `pipeline`, `partition`, `memory` and `hook` replace the base keys as a whole (a selector is not merged with the base one),
except that the extending policy's `rules` and `propagate` entries are placed before the base entries, so they take precedence.
With several bases, later bases take precedence over earlier ones.
A program can extend a policy file the same way by passing a dict, e.g.
`from_yaml({'extends': '/path/to/base.yaml', 'pipeline': {'counts': counts}})`.

## Other Keys

- `version`: the schema version, `1`.
- `strict`: with `true`, an enabled rule (see `when`) that matches no operator is an error,
  and so is a `propagate` entry that no operator is split along (with more than one device per stage).
  Errors and `explain` name rules by their index in the merged rule list.
- `explain`: with `true`, log a summary of the plan: operators per stage,
  operators matched by each rule and operators split along each `propagate` entry,
  the operators not split despite a propagated dimension, partitions and memory groups.

Unknown keys are errors.
