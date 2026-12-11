#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Compile a declarative YAML policy into ``OpPlan`` objects for ``nnscaler.policies.fn``."""

from __future__ import annotations

from collections import Counter
import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import yaml

from nnscaler.graph import IRGraph
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.policies.fn_plan import OpPartition, OpPlan, get_pas_ops
from nnscaler.policies.yaml.selector import Selector, as_list, check_selector_kind, group_calls
from nnscaler.utils import first_or

if TYPE_CHECKING:
    from nnscaler.parallel import ComputeConfig


_logger = logging.getLogger(__name__)

PolicySource = Union[str, os.PathLike, Dict[str, Any]]

# Allowed keys of the top level and of each section.
_KEYS = {
    'policy': {'version', 'extends', 'strict', 'explain', 'pipeline', 'partition', 'memory'},
    'pipeline': {'unit', 'counts', 'colocate_repeated_calls'},
    'partition': {'default', 'propagate', 'rules'},
    'propagate': {'name', 'seed', 'input', 'output', 'dim'},
    'memory': {'rules'},
}
# Keys a rule of each section has besides `match` and `when`.
_RULE_KEYS = {
    'partition': {'partition'},
    'memory': {'mode'},
}


def _check_keys(data: Any, section: str, ctx: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
    unknown = set(data) - _KEYS[section]
    if unknown:
        raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")


def _merge(base: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    """Merge ``child`` over ``base`` section by section.

    Keys of a section replace the base keys, except that child ``rules`` go before the base rules.
    Values inside a section (e.g. a selector) are replaced as a whole,
    since merging two selectors would silently AND their conditions.
    """
    merged = dict(base)
    for key, value in child.items():
        if value is None:
            # An empty YAML section (`memory:`) keeps the base section instead of dropping it.
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            rules = as_list(value.get('rules')) + as_list(base[key].get('rules'))
            merged[key] = {**base[key], **value, **({'rules': rules} if rules else {})}
        else:
            merged[key] = value
    return merged


def load_spec(source: PolicySource, _seen: Tuple[Path, ...] = ()) -> Dict[str, Any]:
    """Load a policy from a YAML file path, YAML text or mapping, with ``extends`` resolved.

    ``extends`` names base files relative to the extending file (or the working directory for text and mappings).
    Later bases take precedence over earlier ones, and the extending policy over all bases.
    """
    base_dir = Path.cwd()
    if isinstance(source, dict):
        data = copy.deepcopy(source)
    elif isinstance(source, os.PathLike) or (isinstance(source, str) and os.path.isfile(source)):
        path = Path(source).resolve()
        if path in _seen:
            raise ValueError(f"Cyclic YAML policy extends: {' -> '.join(map(str, _seen + (path,)))}")
        _seen += (path,)
        base_dir = path.parent
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
    elif isinstance(source, str):
        if '\n' not in source and source.endswith(('.yaml', '.yml')):
            raise FileNotFoundError(f"YAML policy file not found: {source}")
        data = yaml.safe_load(source)
    else:
        raise TypeError(f"Unsupported YAML policy source: {type(source).__name__}")
    data = {} if data is None else data
    _check_keys(data, 'policy', 'YAML policy')

    merged: Dict[str, Any] = {}
    for base in as_list(data.pop('extends', None)):
        base_path = base_dir / Path(base)
        if not base_path.is_file():
            raise FileNotFoundError(f"Extended YAML policy not found: {base_path}")
        merged = _merge(merged, load_spec(base_path, _seen))
    return _merge(merged, data)


class _OutputPartition(NamedTuple):
    """Split an op along dim ``dim`` of its output ``output``; resolved per op by ``resolve``."""
    ctx: str
    output: int
    dim: int

    def resolve(self, node: IRFwOperation) -> OpPartition:
        # OpPartition (like the dim algorithm) indexes the inputs, then the outputs.
        if not 0 <= self.output < len(node.outputs()):
            raise ValueError(f"{self.ctx}: {node} ({node.signature}) has no output {self.output}")
        return OpPartition(input=len(node.inputs()) + self.output, dim=self.dim)


def _parse_partition(value: Any, ctx: str) -> Union[OpPartition, _OutputPartition, None, str]:
    """``replica`` -> None, ``auto`` -> 'auto', ``[input, dim]`` / ``{input, dim}`` -> OpPartition,
    ``{output, dim}`` -> _OutputPartition."""
    if value == 'replica':
        return None
    if value == 'auto':
        return 'auto'
    if isinstance(value, dict) and set(value) == {'output', 'dim'} and all(type(v) is int for v in value.values()):
        if value['output'] < 0:
            raise ValueError(f"{ctx}.output must be non-negative, got {value['output']}")
        return _OutputPartition(ctx, value['output'], value['dim'])
    if isinstance(value, dict) and set(value) == {'input', 'dim'}:
        value = [value['input'], value['dim']]
    if isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value):
        return OpPartition(input=value[0], dim=value[1])
    raise ValueError(f"{ctx} must be 'replica', 'auto', [input, dim], {{input, dim}} or {{output, dim}}, got {value!r}")


class _Rule(NamedTuple):
    ctx: str
    selector: Selector
    # partition rules: the parsed partition; memory rules: the mode
    action: Any
    # pas_config key -> required value; the rule is ignored unless all hold
    when: Dict[str, Any]


class _Propagation(NamedTuple):
    ctx: str
    # `name`, or the location of the entry, in explain and strict messages
    label: str
    # the ops whose tensor dim defines the dim to split
    seed: Selector
    # ('input' | 'output', tensor index, dim index) of the seed tensor dim
    port: str
    index: int
    dim: int


def _parse_propagations(section: Dict[str, Any]) -> List[_Propagation]:
    propagations = []
    for idx, raw in enumerate(as_list(section.get('propagate'))):
        ctx = f'partition.propagate[{idx}]'
        _check_keys(raw, 'propagate', ctx)
        ports = [p for p in ('input', 'output') if p in raw]
        if 'seed' not in raw or len(ports) != 1 or 'dim' not in raw:
            raise ValueError(f"{ctx} requires 'seed', 'dim' and exactly one of 'input' or 'output'")
        index, dim = raw[ports[0]], raw['dim']
        if type(index) is not int or index < 0 or type(dim) is not int:
            raise ValueError(f"{ctx} needs a non-negative tensor index and an int dim, got {ports[0]}={index!r}, dim={dim!r}")
        label = raw.get('name', ctx)
        if 'name' in raw and (not isinstance(label, str) or not label):
            raise ValueError(f"{ctx}.name must be a non-empty string, got {label!r}")
        if any(p.label == label for p in propagations):
            raise ValueError(f"{ctx}.name {label!r} is already used by another propagate entry")
        propagations.append(_Propagation(
            ctx, label, Selector.from_dict(raw['seed'], f'{ctx}.seed'), ports[0], index, dim,
        ))
    return propagations


def _parse_rules(section: Dict[str, Any], name: str) -> List[_Rule]:
    rules = []
    for idx, raw in enumerate(as_list(section.get('rules'))):
        ctx = f'{name}.rules[{idx}]'
        if not isinstance(raw, dict):
            raise ValueError(f"{ctx} must be a mapping, got {type(raw).__name__}")
        unknown = set(raw) - _RULE_KEYS[name] - {'match', 'when'}
        if unknown:
            raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")
        if 'match' not in raw:
            raise ValueError(f"{ctx} requires 'match', a selector of the operators")
        when = raw.get('when') or {}
        if not isinstance(when, dict):
            raise ValueError(f"{ctx}.when must be a mapping of pas_config keys to values, got {when!r}")
        if name == 'partition':
            if 'partition' not in raw:
                raise ValueError(f"{ctx} requires 'partition'")
            action = _parse_partition(raw['partition'], f'{ctx}.partition')
        else:
            action = raw.get('mode', 'recompute')
            if action not in ('recompute', 'offload', 'none'):
                raise ValueError(f"{ctx}.mode must be 'recompute', 'offload' or 'none', got {action!r}")
        if name == 'memory':
            # Memory rules recompute or offload whole module calls or region runs.
            check_selector_kind(raw['match'], 'region selector', f'{ctx}.match')
        selector = Selector.from_dict(raw['match'], f'{ctx}.match')
        rules.append(_Rule(ctx, selector, action, when))
    return rules


class YamlPolicy:
    """A parsed YAML policy; call it as a ``policies.fn`` policy: ``policy(graph, cfg) -> List[OpPlan]``."""

    def __init__(self, source: PolicySource, *, explain: Optional[bool] = None):
        spec = load_spec(source)
        version = spec.get('version', 1)
        if version != 1:
            raise ValueError(f"Unsupported YAML policy version {version!r}, expected 1")
        self.strict = bool(spec.get('strict', False))
        self.explain = bool(spec.get('explain', False)) if explain is None else explain

        pipeline = spec.get('pipeline')
        self.unit, self.counts, self.colocate_repeated_calls = None, None, True
        if pipeline is not None:
            _check_keys(pipeline, 'pipeline', 'pipeline')
            if 'unit' not in pipeline or 'counts' not in pipeline:
                raise ValueError("pipeline requires both 'unit' and 'counts'")
            check_selector_kind(pipeline['unit'], 'module selector', 'pipeline.unit')
            self.unit = Selector.from_dict(pipeline['unit'], 'pipeline.unit')
            self.counts = self._parse_counts(pipeline['counts'])
            self.colocate_repeated_calls = pipeline.get('colocate_repeated_calls', True)
            if not isinstance(self.colocate_repeated_calls, bool):
                raise ValueError(
                    f"pipeline.colocate_repeated_calls must be true or false, got {self.colocate_repeated_calls!r}"
                )

        partition = spec.get('partition') or {}
        _check_keys(partition, 'partition', 'partition')
        self.default = partition.get('default', 'auto')
        if self.default not in ('auto', 'replica'):
            raise ValueError(f"partition.default must be 'auto' or 'replica', got {self.default!r}")
        self.propagations = _parse_propagations(partition)
        self.partition_rules = _parse_rules(partition, 'partition')

        memory = spec.get('memory') or {}
        _check_keys(memory, 'memory', 'memory')
        self.memory_rules = _parse_rules(memory, 'memory')

    @staticmethod
    def _parse_counts(counts: Any) -> List[List[int]]:
        """Units per stage as rows, one per pass over the pipeline ranks, each with one count per rank."""
        rows = counts if counts and all(isinstance(r, list) for r in counts) else [counts]
        if not all(
            isinstance(r, list) and r and all(type(c) is int and c >= 0 for c in r) for r in rows
        ) or len({len(r) for r in rows}) != 1:
            raise ValueError(
                "pipeline.counts must be a list of non-negative unit counts, "
                f"or a list of equally long such lists (one per pass over the pipeline ranks), got {counts!r}"
            )
        return rows

    def __call__(self, graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
        nodes = get_pas_ops(graph)
        stage_of, pp_size = self._assign_stages(nodes, cfg)
        if cfg.plan_ngpus % pp_size:
            raise ValueError(f"plan_ngpus {cfg.plan_ngpus} is not divisible by the pipeline size {pp_size}")
        tp_size = cfg.plan_ngpus // pp_size

        # rule or propagation -> number of ops it covers; propagation -> number of seed dims
        hits: Dict[str, int] = {}
        seed_dims: Dict[str, int] = {}
        partitions, unsplit = self._assign_partitions(nodes, stage_of, tp_size, cfg, hits, seed_dims)
        recompute_ids, offload_ids = self._assign_memory(nodes, stage_of, cfg, hits)

        if self.strict and any(n == 0 for n in hits.values()):
            raise ValueError(f"YAML policy rules or propagations cover no operator: {[c for c, n in hits.items() if n == 0]}")
        if self.explain:
            _logger.info(self._explain(
                nodes, stage_of, pp_size, tp_size, hits, seed_dims, partitions, unsplit,
                recompute_ids, offload_ids,
            ))

        return [
            OpPlan(
                op=node,
                stage_id=stage_of[node],
                partition=partitions[node],
                recompute_id=recompute_ids.get(node, -1),
                offload_id=offload_ids.get(node, -1),
                pre_hook=getattr(node, 'pre_hook', None),
                post_hook=getattr(node, 'post_hook', None),
                hook_meta=getattr(node, 'hook_meta', None),
            )
            for node in nodes
        ]

    @staticmethod
    def _explain(nodes, stage_of, pp_size, tp_size, hits, seed_dims, partitions, unsplit,
                 recompute_ids, offload_ids) -> str:
        nstages = max(stage_of.values(), default=0) + 1
        per_stage = Counter(stage_of.values())
        decided = Counter(
            'replica' if p is None else 'auto' if p == 'auto' else f'[{p.input}, {p.dim}]'
            for p in partitions.values()
        )
        return '\n'.join([
            f"YAML policy: {len(nodes)} ops, {nstages} stages, pipeline size {pp_size}, tensor parallel size {tp_size}",
            '  ops per stage: ' + ', '.join(str(per_stage[s]) for s in range(nstages)),
            '  ops per rule or propagation: ' + ', '.join(f'{c}={n}' for c, n in hits.items()),
            # A seed that selects too many ops pulls in unrelated dims.
            '  dims per propagation seed: ' + (', '.join(f'{c}={n}' for c, n in seed_dims.items()) or 'none'),
            '  partitions: ' + ', '.join(f'{k}={v}' for k, v in sorted(decided.items())),
            # Where a propagated dim stops (a rule, or no splittable annotation),
            # a rule or another propagation may be needed.
            '  not split despite a propagated dim: '
            + (', '.join(f'{sig}={n}' for sig, n in unsplit.most_common()) or 'none'),
            f"  recompute: {len(set(recompute_ids.values()))} groups ({len(recompute_ids)} ops); "
            f"offload: {len(set(offload_ids.values()))} groups ({len(offload_ids)} ops)",
        ])

    def _assign_stages(self, nodes: Sequence[IRFwOperation], cfg: 'ComputeConfig') -> Tuple[Dict[IRFwOperation, int], int]:
        """Place module calls of ``pipeline.unit`` by ``pipeline.counts``, other ops by their neighbors.

        Ops before the first unit go to stage 0, ops between units follow the previous unit,
        and ops after the last unit go to the last stage,
        so the first and last stages may hold no unit at all (e.g. only embedding or loss).
        """
        if self.unit is None:
            return {n: 0 for n in nodes}, 1
        counts = [c for row in self.counts for c in row]
        nstages = len(counts)
        # policies.fn reads the pipeline size from pas_config (default: one rank per stage),
        # so the rows only map to passes over the ranks when it is set to the row length.
        pp_size = cfg.pas_config.get('pipeline_size', nstages) if nstages > 1 else 1
        if len(self.counts) > 1 and pp_size != len(self.counts[0]):
            raise ValueError(
                f"pipeline.counts has {len(self.counts[0])} counts per row (one per pipeline rank), "
                f"but pas_config['pipeline_size'] is {cfg.pas_config.get('pipeline_size')}"
            )
        expected_nstages = cfg.pas_config.get('pipeline_nstages')
        if isinstance(expected_nstages, int) and expected_nstages != nstages:
            raise ValueError(f"pipeline.counts defines {nstages} stages, but pas_config['pipeline_nstages'] is {expected_nstages}")

        calls = group_calls(nodes, self.unit, set(self.unit.select(nodes)))
        if len(calls) != sum(counts):
            raise ValueError(f"pipeline.counts places {sum(counts)} units, but pipeline.unit matched {len(calls)} module calls")
        unit_stages = [s for s, c in enumerate(counts) for _ in range(c)]
        stage_of_unit_op = {n: s for call, s in zip(calls, unit_stages) for n in call}
        last_unit_op = calls[-1][-1] if calls else None
        stage_of, stage, after_units = {}, 0, last_unit_op is None
        for node in nodes:
            stage = nstages - 1 if after_units else stage_of_unit_op.get(node, stage)
            stage_of[node] = stage
            after_units = after_units or node is last_unit_op
        # policies.fn needs consecutive non-empty stages.
        # Only the first and last stages can get ops without units (preamble and tail).
        empty = sorted(set(range(nstages)) - set(stage_of.values()))
        if empty:
            raise ValueError(f"pipeline.counts leaves empty pipeline stages {empty}: {self.counts}")
        if self.colocate_repeated_calls:
            # A module called in stages on different ranks needs its parameters on all of them:
            # policies.fn then keeps them on the first stage and sends them to the others as activations.
            ranks: Dict[str, set] = {}
            for call, call_stage in zip(calls, unit_stages):
                ranks.setdefault(self.unit.call_key(call[0])[0], set()).add(call_stage % pp_size)
            spread = {fqn: sorted(r) for fqn, r in ranks.items() if len(r) > 1}
            if spread:
                raise ValueError(
                    f"pipeline.counts runs repeated calls of a module on different pipeline ranks "
                    f"(module: ranks, pipeline size {pp_size}): {spread}. "
                    "Change pipeline.counts, or set pipeline.colocate_repeated_calls: false to allow it."
                )
        return stage_of, pp_size

    @staticmethod
    def _first_match(
        rules: List[_Rule], nodes: Sequence[IRFwOperation], stage_of: Dict[IRFwOperation, int],
        cfg: 'ComputeConfig', hits: Dict[str, int],
    ) -> Dict[IRFwOperation, Tuple[int, _Rule]]:
        """Map each op to the first enabled rule that selects it, as ``(rule index, rule)``."""
        winner: Dict[IRFwOperation, Tuple[int, _Rule]] = {}
        for idx, rule in enumerate(rules):
            if not all(
                (bool(cfg.pas_config.get(k)) if isinstance(v, bool) else cfg.pas_config.get(k)) == v
                for k, v in rule.when.items()
            ):
                continue
            matched = rule.selector.select(nodes, stage_of)
            hits[rule.ctx] = len(matched)
            for node in matched:
                winner.setdefault(node, (idx, rule))
        return winner

    def _assign_partitions(self, nodes, stage_of, tp_size, cfg, hits, seed_dims) -> Tuple[Dict[IRFwOperation, Any], Counter]:
        """Partition each op by its first matching rule, else along the first propagated dim it has, else by default.

        Returns:
            the partition of each op, and the signatures of ops that have a propagated dim but are not split along it.
        """
        winner = self._first_match(self.partition_rules, nodes, stage_of, cfg, hits)
        if tp_size == 1:
            # Nothing is partitioned, so propagation seeds are not needed (nor validated).
            return {n: None for n in nodes}, Counter()
        dims = [(p.label, self._seed_dims(p, nodes, stage_of)) for p in self.propagations]
        for ctx, value_ids in dims:
            hits[ctx], seed_dims[ctx] = 0, len(value_ids)
        default = None if self.default == 'replica' else 'auto'
        partitions, unsplit = {}, Counter()
        for node in nodes:
            split = first_or(
                ((ctx, p) for ctx, value_ids in dims for p in self._partitions_along(node, value_ids, tp_size)),
            )
            if node in winner:
                partitions[node] = self._rule_partition(winner[node][1], node)
            elif split is not None:
                hits[split[0]] += 1
                partitions[node] = split[1]
            else:
                partitions[node] = default
            if (split is None or partitions[node] != split[1]) and self._has_dim(node, dims):
                unsplit[node.signature] += 1
        return partitions, unsplit

    @staticmethod
    def _rule_partition(rule: _Rule, node: IRFwOperation) -> Union[OpPartition, None, str]:
        action = rule.action
        if not isinstance(action, (OpPartition, _OutputPartition)):
            return action
        # Otherwise `fn` rejects the op without naming the rule that selected it.
        if not isinstance(node, IRDimops):
            raise ValueError(
                f"{rule.ctx}: {node} ({node.signature}) cannot be split as it is not a dimension operator; "
                f"narrow the rule's match, e.g. with 'signature'"
            )
        return action.resolve(node) if isinstance(action, _OutputPartition) else action

    @staticmethod
    def _has_dim(node: IRFwOperation, dims) -> bool:
        """Whether a (partitionable) op consumes a propagated dim; Python functions like ``getattr`` only read metadata."""
        return not isinstance(node, IRPyFunc) and any(
            track.value_id in value_ids
            for _, value_ids in dims
            for tensor in node.inputs() if isinstance(tensor, IRSubTensor)
            for track in tensor.dim_tracks
        )

    @staticmethod
    def _seed_dims(propagation: _Propagation, nodes, stage_of) -> set:
        """Value ids of the seed tensor dims.

        Ops tag every tensor dim with a value track,
        and annotations give dims that must have the same length (e.g. ``l`` in ``l h -> l h``) the same track,
        so these ids follow the seed dim through the graph, e.g. the token dim through all layers.
        """
        seeds = propagation.seed.select(nodes, stage_of)
        value_ids = set()
        for node in seeds:
            tensors = node.inputs() if propagation.port == 'input' else node.outputs()
            tensor = tensors[propagation.index] if propagation.index < len(tensors) else None
            if isinstance(tensor, IRSubTensor) and -len(tensor.shape) <= propagation.dim < len(tensor.shape):
                value_ids.add(tensor.dim_tracks[propagation.dim].value_id)
        if not value_ids:
            raise ValueError(
                f"{propagation.ctx}.seed selects no operator with a tensor {propagation.port} {propagation.index} "
                f"that has dim {propagation.dim}"
            )
        return value_ids

    @staticmethod
    def _partitions_along(node: IRFwOperation, value_ids: set, tp_size: int):
        """Partitions of ``node`` along an input dim tracked by ``value_ids`` that can be split ``tp_size`` ways.

        Candidates for the same annotation identifier (e.g. ``l`` of both inputs of ``l h, l h -> l h``) are equivalent.
        When the dim appears under several identifiers (e.g. ``m`` and ``n`` of ``q @ k.T``),
        the first input dim wins, so callers take the first candidate.
        """
        if not isinstance(node, IRDimops):
            return
        for idx, tensor in enumerate(node.inputs()):
            if not isinstance(tensor, IRSubTensor):
                continue
            for dim, track in enumerate(tensor.dim_tracks):
                if track.value_id in value_ids and node.algorithm('dim').satisfy(idx=idx, dim=dim, num=tp_size):
                    yield OpPartition(input=idx, dim=dim)

    def _assign_memory(self, nodes, stage_of, cfg, hits) -> Tuple[Dict[IRFwOperation, int], Dict[IRFwOperation, int]]:
        """Make one group of each run (module call or region run) that a rule selects, split at stage boundaries.

        Hooked ops are recomputed as well: the generated code skips hooks in the replay (see ``call_hook``).
        """
        winner = self._first_match(self.memory_rules, nodes, stage_of, cfg, hits)
        ids: Dict[str, Dict[IRFwOperation, int]] = {'recompute': {}, 'offload': {}}
        ngroups = {'recompute': 0, 'offload': 0}
        prev = None
        for node in nodes:
            idx, rule = winner.get(node, (None, None))
            mode = rule.action if rule else 'none'
            if mode == 'none':
                prev = None
                continue
            key = (idx, stage_of[node], rule.selector.call_key(node))
            if key != prev:
                ngroups[mode] += 1
                prev = key
            ids[mode][node] = ngroups[mode] - 1
        return ids['recompute'], ids['offload']


def from_yaml(source: PolicySource, *, explain: Optional[bool] = None) -> YamlPolicy:
    """Create a ``policies.fn`` policy from a YAML file path, YAML text or mapping."""
    return YamlPolicy(source, explain=explain)


def pas_yaml(graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
    """Predefined policy ``'yaml'``: run the YAML policy given by ``pas_config['yaml']`` (path or mapping)."""
    source = cfg.pas_config.get('yaml')
    if source is None:
        raise ValueError("pas_policy='yaml' requires pas_config['yaml'] (a YAML policy path or mapping)")
    return YamlPolicy(source)(graph, cfg)
