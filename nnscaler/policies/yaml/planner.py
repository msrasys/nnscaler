#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TYPE_CHECKING, Union

from nnscaler.graph import IRGraph
from nnscaler.ir.operator import IRFwOperation
from nnscaler.policies.fn import OpPartition, OpPlan, get_pas_ops
from nnscaler.policies.yaml.completion import CompletionResult, complete_tensor_partitions
from nnscaler.policies.yaml.selector import NodeSelector, _compile_signature_glob, group_calls, select_nodes

if TYPE_CHECKING:
    from nnscaler.parallel import ComputeConfig

_logger = logging.getLogger(__name__)


@dataclass
class PipelineSpec:
    """Declarative pipeline stage assignment specification."""
    unit: Optional[NodeSelector] = None
    # 1D list for flat PP (e.g. [6, 6]), 2D list for VPP chunks (e.g. [[3, 3], [3, 3]])
    counts: Optional[Union[List[int], List[List[int]]]] = None
    # Explicit stage-start selectors: first matched op of each selector starts a new stage
    boundaries: Optional[List[NodeSelector]] = None
    between: Literal['follow_prev', 'follow_next'] = 'follow_prev'
    tail: Literal['last_stage', 'follow_prev'] = 'last_stage'
    check_shared_module_same_rank: bool = False


@dataclass
class TensorRule:
    """One declarative tensor-parallel rule."""
    match: NodeSelector
    partition: Optional[Union[OpPartition, Literal['replica']]] = None
    allowed: Optional[List[Union[OpPartition, Literal['replica']]]] = None
    # None inherits `TensorSpec.strict` (optional = not strict)
    optional: Optional[bool] = None


@dataclass
class TensorSpec:
    """Declarative tensor-parallel rules and automatic completion settings."""
    rules: List[TensorRule] = field(default_factory=list)
    propagate: Literal['bidirectional_min_comm', 'none'] = 'bidirectional_min_comm'
    intra_stage_only: bool = True
    skip_dynamic_dims: bool = True
    strict: bool = True


@dataclass
class MemoryRule:
    """One declarative recompute / saved-tensor CPU offload rule."""
    match: NodeSelector
    mode: Literal['recompute', 'offload', 'none'] = 'recompute'
    group_by: Literal['module_call', 'rule', 'stage'] = 'module_call'
    skip_hooked: bool = True
    allow_hooks: Tuple[str, ...] = ()
    optional: bool = False


@dataclass
class PolicySpec:
    """Top-level declarative PAS specification that compiles to OpPlans for `policies.fn`."""
    version: int = 1
    pipeline: Optional[PipelineSpec] = None
    tensor: Optional[TensorSpec] = None
    memory: List[MemoryRule] = field(default_factory=list)
    preserve_hooks: bool = True
    explain: bool = False


def _assign_by_counts(
    nodes: Sequence[IRFwOperation],
    spec: PipelineSpec,
    pp_size: Optional[int],
) -> Tuple[Dict[IRFwOperation, int], int, str]:
    assert spec.counts is not None
    if spec.unit is None:
        raise ValueError("pipeline.counts requires pipeline.unit to be set")
    if not spec.counts:
        raise ValueError("pipeline.counts cannot be empty")

    if isinstance(spec.counts[0], (list, tuple)):
        chunks = [list(c) for c in spec.counts]  # type: ignore[arg-type]
        if len({len(c) for c in chunks}) != 1 or not chunks[0]:
            raise ValueError(f"All VPP chunks in pipeline.counts must have the same non-empty length, got {chunks}")
        flat_counts = [cnt for chunk in chunks for cnt in chunk]
        effective_pp_size = pp_size if pp_size is not None else len(chunks[0])
    else:
        flat_counts = [int(c) for c in spec.counts]  # type: ignore[arg-type]
        effective_pp_size = pp_size if pp_size is not None else len(flat_counts)

    if any(c < 0 for c in flat_counts):
        raise ValueError(f"pipeline.counts cannot contain negative values: {flat_counts}")

    nstages = len(flat_counts)
    unit_groups = group_calls(nodes, spec.unit)
    if len(unit_groups) != sum(flat_counts):
        raise ValueError(
            f"pipeline.counts sums to {sum(flat_counts)} units, "
            f"but pipeline.unit matched {len(unit_groups)} module calls"
        )

    unit_to_stage = [sid for sid, cnt in enumerate(flat_counts) for _ in range(cnt)]
    empty_mid = sorted(set(range(1, nstages - 1)) - set(unit_to_stage))
    if empty_mid:
        raise ValueError(f"pipeline.counts leaves empty intermediate stages: {empty_mid}")

    if spec.check_shared_module_same_rank and effective_pp_size > 0:
        fqn_ranks: Dict[str, set[int]] = {}
        for grp, sid in zip(unit_groups, unit_to_stage):
            fqn = spec.unit.matched_module_fqn(grp[0])
            if fqn is not None:
                fqn_ranks.setdefault(fqn, set()).add(sid % effective_pp_size)
        mismatched = {fqn: sorted(ranks) for fqn, ranks in fqn_ranks.items() if len(ranks) > 1}
        if mismatched:
            raise ValueError(
                f"Shared module invocations land on different physical ranks (pp_size={effective_pp_size}): "
                f"{mismatched}"
            )

    node_to_idx = {n: i for i, n in enumerate(nodes)}
    # (start_idx, end_idx, stage_id) for each unit invocation
    unit_spans = [
        (min(node_to_idx[n] for n in grp), max(node_to_idx[n] for n in grp), sid)
        for grp, sid in zip(unit_groups, unit_to_stage)
    ]

    if not unit_spans:
        return {n: 0 for n in nodes}, nstages, f"counts mode: 0 unit calls across {nstages} stages"

    stage_map: Dict[IRFwOperation, int] = {}
    for i in range(unit_spans[0][0]):
        stage_map[nodes[i]] = 0
    for u_idx, (start, end, sid) in enumerate(unit_spans):
        for i in range(start, end + 1):
            stage_map[nodes[i]] = sid
        if u_idx + 1 < len(unit_spans):
            next_start, _, next_sid = unit_spans[u_idx + 1]
            gap_stage = sid if spec.between == 'follow_prev' else next_sid
            for i in range(end + 1, next_start):
                stage_map[nodes[i]] = gap_stage
    tail_stage = (nstages - 1) if spec.tail == 'last_stage' else unit_spans[-1][2]
    for i in range(unit_spans[-1][1] + 1, len(nodes)):
        stage_map[nodes[i]] = tail_stage

    return stage_map, nstages, f"counts mode: {len(unit_groups)} unit calls across {nstages} stages"


def _assign_by_boundaries(
    nodes: Sequence[IRFwOperation],
    boundaries: Sequence[NodeSelector],
) -> Tuple[Dict[IRFwOperation, int], int, str]:
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    cut_indices: List[int] = []
    for b_idx, boundary_sel in enumerate(boundaries):
        matched = select_nodes(nodes, boundary_sel)
        if not matched:
            raise ValueError(f"pipeline.boundaries[{b_idx}] matched 0 operators: {boundary_sel}")
        cut_idx = node_to_idx[matched[0]]
        if cut_idx == 0:
            raise ValueError(f"pipeline.boundaries[{b_idx}] matched the very first operator (index 0)")
        if cut_indices and cut_idx <= cut_indices[-1]:
            raise ValueError(
                f"pipeline.boundaries[{b_idx}] matched operator index {cut_idx}, "
                f"which is not strictly after previous boundary {cut_indices[-1]}"
            )
        cut_indices.append(cut_idx)

    cut_set = set(cut_indices)
    stage_map: Dict[IRFwOperation, int] = {}
    cur_stage = 0
    for i, node in enumerate(nodes):
        if i in cut_set:
            cur_stage += 1
        stage_map[node] = cur_stage
    nstages = len(cut_indices) + 1
    return stage_map, nstages, f"boundaries mode: {len(cut_indices)} cuts across {nstages} stages"


def assign_pipeline_stages(
    nodes: Sequence[IRFwOperation],
    spec: Optional[PipelineSpec],
    *,
    pp_size: Optional[int] = None,
) -> Tuple[Dict[IRFwOperation, int], int, List[str]]:
    """Assign a continuous 0-based ``stage_id`` to every operator in ``nodes``."""
    if not nodes:
        return {}, 1, []
    if spec is None:
        return {n: 0 for n in nodes}, 1, []
    if (spec.counts is None) == (spec.boundaries is None):
        raise ValueError("pipeline spec must specify exactly one of 'counts' or 'boundaries'")

    if spec.counts is not None:
        stage_map, nstages, note = _assign_by_counts(nodes, spec, pp_size)
    else:
        assert spec.boundaries is not None
        stage_map, nstages, note = _assign_by_boundaries(nodes, spec.boundaries)

    seen_stages = set(stage_map.values())
    if seen_stages != set(range(nstages)):
        raise ValueError(f"Assigned pipeline stages {sorted(seen_stages)} do not cover 0..{nstages - 1}")
    prev = 0
    for node in nodes:
        sid = stage_map[node]
        if sid not in (prev, prev + 1):
            raise ValueError(f"Pipeline stage_id jumped from {prev} to {sid} at operator {node} ({node.signature})")
        prev = sid

    return stage_map, nstages, [note]


def _hook_allows_recompute(hook: Any, allow_patterns: Sequence[Any]) -> bool:
    if hook is None or getattr(hook, 'allow_recompute', False):
        return True
    if not allow_patterns:
        return False
    short = getattr(hook, '__name__', '')
    qual = getattr(hook, '__qualname__', short)
    mod = getattr(hook, '__module__', '')
    full = f'{mod}.{qual}' if mod else qual
    return any(p.match(short) or p.match(full) for p in allow_patterns)


def assign_memory_groups(
    nodes: Sequence[IRFwOperation],
    rules: Sequence[MemoryRule],
    stage_map: Dict[IRFwOperation, int],
) -> Tuple[Dict[IRFwOperation, int], Dict[IRFwOperation, int], Dict[str, Any]]:
    """Assign contiguous, intra-stage, mutually exclusive ``recompute_id`` / ``offload_id``."""
    # node -> (mode, group_key, skip_hooked, compiled_allow_hook_patterns)
    node_assignment: Dict[IRFwOperation, Tuple[str, Any, bool, Tuple[Any, ...]]] = {}
    rule_hit_counts: List[int] = []

    for rule_idx, rule in enumerate(rules):
        matched = select_nodes(nodes, rule.match, stage_map=stage_map)
        rule_hit_counts.append(len(matched))
        if not matched and not rule.optional:
            raise ValueError(f"memory rule #{rule_idx} matched 0 operators: {rule.match}")

        allow_patterns = tuple(_compile_signature_glob(pat) for pat in rule.allow_hooks)
        for node in matched:
            if rule.mode == 'none':
                node_assignment.pop(node, None)
                continue
            if rule.group_by == 'module_call':
                fqn = rule.match.matched_module_fqn(node)
                calls = node.module_call_stack or {}
                gkey: Any = ('module_call', fqn, calls.get(fqn) if fqn is not None else None)
            elif rule.group_by == 'rule':
                gkey = ('rule', rule_idx)
            else:
                gkey = ('stage', stage_map[node])
            node_assignment[node] = (rule.mode, gkey, rule.skip_hooked, allow_patterns)

    group_ids: Dict[str, Dict[IRFwOperation, int]] = {'recompute': {}, 'offload': {}}
    cur_id = {'recompute': -1, 'offload': -1}
    cur_key: Dict[str, Optional[Tuple[Any, int]]] = {'recompute': None, 'offload': None}
    skipped_hook_ops = 0

    for node in nodes:
        entry = node_assignment.get(node)
        if entry is None:
            cur_key['recompute'] = cur_key['offload'] = None
            continue

        mode, gkey, skip_hooked, allow_patterns = entry
        other = 'offload' if mode == 'recompute' else 'recompute'
        cur_key[other] = None

        if mode == 'recompute' and skip_hooked and (
            not _hook_allows_recompute(getattr(node, 'pre_hook', None), allow_patterns)
            or not _hook_allows_recompute(getattr(node, 'post_hook', None), allow_patterns)
        ):
            skipped_hook_ops += 1
            cur_key['recompute'] = None
            continue

        full_key = (gkey, stage_map[node])
        if full_key != cur_key[mode]:
            cur_id[mode] += 1
            cur_key[mode] = full_key
        group_ids[mode][node] = cur_id[mode]

    stats = {
        'rule_hit_counts': rule_hit_counts,
        'recompute_groups': cur_id['recompute'] + 1,
        'recompute_ops': len(group_ids['recompute']),
        'offload_groups': cur_id['offload'] + 1,
        'offload_ops': len(group_ids['offload']),
        'skipped_hook_ops': skipped_hook_ops,
    }
    return group_ids['recompute'], group_ids['offload'], stats


def _format_explain(
    nodes: Sequence[IRFwOperation],
    stage_map: Dict[IRFwOperation, int],
    nstages: int,
    tp_size: int,
    pp_notes: Sequence[str],
    tensor_rule_hits: Sequence[int],
    completion: CompletionResult,
    mem_stats: Dict[str, Any],
) -> str:
    stage_counts = Counter(stage_map.values())
    reason_counts = Counter(completion.reasons.values())
    lines = [
        f"Declarative PAS Plan Summary: ops={len(nodes)}, nstages={nstages}, tp_size={tp_size}",
        *(f"  pipeline: {note}" for note in pp_notes),
        "  stages: " + ', '.join(f"stage {s}: {stage_counts[s]} ops" for s in range(nstages)),
    ]
    if tensor_rule_hits:
        lines.append("  tensor rule hits: " + ', '.join(f"rule#{i}={c}" for i, c in enumerate(tensor_rule_hits)))
    lines.append("  tensor decisions: " + ', '.join(f"{k}={v}" for k, v in sorted(reason_counts.items())))
    lines.append(f"  redistribution edges: {len(completion.redistributions)}")
    for red in completion.redistributions[:10]:
        lines.append(
            f"    {red.src.name}({red.src_layout.split_dim}, partial={red.src_layout.is_partial}) -> "
            f"{red.dst.name}({red.dst_layout.split_dim}, partial={red.dst_layout.is_partial}) "
            f"tensor={red.tensor.shape} cost={red.cost}"
        )
    if len(completion.redistributions) > 10:
        lines.append(f"    ... ({len(completion.redistributions) - 10} more edges)")
    lines.append(
        f"  memory: recompute={mem_stats['recompute_groups']} groups ({mem_stats['recompute_ops']} ops), "
        f"offload={mem_stats['offload_groups']} groups ({mem_stats['offload_ops']} ops), "
        f"skipped_hook_ops={mem_stats['skipped_hook_ops']}"
    )
    return '\n'.join(lines)


def build_op_plans(
    graph: IRGraph,
    cfg: 'ComputeConfig',
    spec: PolicySpec,
) -> Tuple[List[OpPlan], str]:
    """Compile a ``PolicySpec`` against ``graph`` and ``cfg`` into a list of ``OpPlan``."""
    nodes = get_pas_ops(graph)

    pp_size_cfg = cfg.pas_config.get('pipeline_size', None)
    stage_map, nstages, pp_notes = assign_pipeline_stages(nodes, spec.pipeline, pp_size=pp_size_cfg)

    pp_size = 1 if nstages == 1 else (pp_size_cfg if pp_size_cfg is not None else nstages)
    if cfg.plan_ngpus % pp_size != 0:
        raise ValueError(f"plan_ngpus ({cfg.plan_ngpus}) must be divisible by pipeline_size ({pp_size})")
    tp_size = cfg.plan_ngpus // pp_size

    fixed_partitions: Dict[IRFwOperation, Optional[OpPartition]] = {}
    allowed_partitions: Dict[IRFwOperation, List[Optional[OpPartition]]] = {}
    tensor_rule_hits: List[int] = []

    tensor_spec = spec.tensor or TensorSpec()
    for rule_idx, rule in enumerate(tensor_spec.rules):
        matched = select_nodes(nodes, rule.match, stage_map=stage_map)
        tensor_rule_hits.append(len(matched))
        is_optional = (not tensor_spec.strict) if rule.optional is None else rule.optional
        if not matched and not is_optional:
            raise ValueError(f"tensor rule #{rule_idx} matched 0 operators: {rule.match}")

        if rule.partition is not None:
            resolved = None if rule.partition == 'replica' else rule.partition
            for node in matched:
                fixed_partitions[node] = resolved
                allowed_partitions.pop(node, None)
        elif rule.allowed is not None:
            resolved_list = [None if item == 'replica' else item for item in rule.allowed]
            for node in matched:
                allowed_partitions[node] = resolved_list
                fixed_partitions.pop(node, None)

    if tensor_spec.propagate == 'none':
        completion = CompletionResult(
            partitions={n: fixed_partitions.get(n, None) for n in nodes},
            reasons={n: ('anchor' if n in fixed_partitions else 'default_replica') for n in nodes},
            redistributions=[],
        )
    else:
        completion = complete_tensor_partitions(
            nodes,
            tp_size,
            fixed_partitions=fixed_partitions,
            allowed_partitions=allowed_partitions,
            stage_map=stage_map,
            intra_stage_only=tensor_spec.intra_stage_only,
            skip_dynamic_dims=tensor_spec.skip_dynamic_dims,
        )

    recompute_ids, offload_ids, mem_stats = assign_memory_groups(nodes, spec.memory, stage_map)

    plans = [
        OpPlan(
            op=node,
            recompute_id=recompute_ids.get(node, -1),
            offload_id=offload_ids.get(node, -1),
            stage_id=stage_map[node],
            partition=completion.partitions[node],
            pre_hook=getattr(node, 'pre_hook', None) if spec.preserve_hooks else None,
            post_hook=getattr(node, 'post_hook', None) if spec.preserve_hooks else None,
            hook_meta=getattr(node, 'hook_meta', None) if spec.preserve_hooks else None,
        )
        for node in nodes
    ]

    report = _format_explain(
        nodes, stage_map, nstages, tp_size, pp_notes, tensor_rule_hits, completion, mem_stats
    )
    if spec.explain:
        _logger.info('\n' + report)
    return plans, report
