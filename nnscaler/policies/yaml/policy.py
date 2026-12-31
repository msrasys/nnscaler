#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Compile a declarative YAML policy into ``OpPlan`` objects for ``nnscaler.policies.fn``."""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import inspect
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, NamedTuple, Optional, Sequence, Set, Tuple, TYPE_CHECKING, Union

import yaml

from nnscaler.graph import IRGraph
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.policies.fn_plan import OpPartition, OpPlan, get_pas_ops
from nnscaler.policies.yaml.selector import Selector, as_list, check_selector_kind
from nnscaler.utils import first_or, load_type

if TYPE_CHECKING:
    from nnscaler.parallel import ComputeConfig


_logger = logging.getLogger(__name__)

PolicySource = Union[str, os.PathLike, Dict[str, Any]]
PartitionSpec = Union[OpPartition, None, Literal['auto']]
RulePartition = Union[OpPartition, '_OutputPartition', None, Literal['auto']]
MemoryMode = Literal['recompute', 'offload', 'none']
HookFn = Optional[Callable[..., None]]
RuleAction = Union[RulePartition, MemoryMode, '_HookAction']
# (label, value_ids, optional set of operators in `match` scope)
PropagatedDims = List[Tuple[str, Set[int], Optional[Set[IRFwOperation]]]]

# Allowed keys of the top level and of each section.
_KEYS = {
    'policy': {'version', 'extends', 'strict', 'explain', 'pipeline', 'partition', 'memory', 'hook'},
    'pipeline': {'unit', 'counts', 'colocate_repeated_calls'},
    'partition': {'default', 'propagate', 'rules'},
    'propagate': {'name', 'seed', 'input', 'output', 'dim', 'match'},
    'memory': {'rules'},
    'hook': {'rules'},
}
# Keys a rule of each section has besides `match` and `when`.
_RULE_KEYS = {
    'partition': {'partition'},
    'memory': {'mode'},
    'hook': {'pre', 'post', 'meta'},
}


def _check_keys(data: object, section: str, ctx: str) -> None:
    """Ensure ``data`` is a mapping whose keys are all allowed for ``section``."""
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
    unknown = set(data) - _KEYS[section]
    if unknown:
        raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")


def _merge(base: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    """Merge ``child`` over ``base`` section by section.
    The assumption here is we only need to merge two-level dicts.
    For deeper nested structures, the child section completely replaces the base section.

    Keys of a section replace the base keys, except that child ``rules`` and ``propagate`` entries
    go before the base entries (matching first-match precedence).
    Values inside a section (e.g. a selector) are replaced as a whole,
    since merging two selectors would silently AND their conditions.
    """
    merged = dict(base)
    for key, value in child.items():
        if value is None:
            # An empty YAML section (`memory:`) keeps the base section instead of dropping it.
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            combined = {**base[key], **value}
            for list_key in ('rules', 'propagate'):
                items = as_list(value.get(list_key)) + as_list(base[key].get(list_key))
                if items:
                    combined[list_key] = items
            merged[key] = combined
        else:
            merged[key] = value
    return merged


def load_spec(source: PolicySource, _seen: Tuple[Path, ...] = ()) -> Dict[str, Any]:
    """Load a policy from a YAML file path or mapping, with ``extends`` resolved.

    ``extends`` names base files relative to the extending file (or the working directory for mappings).
    Later bases take precedence over earlier ones, and the extending policy over all bases.
    """
    base_dir = Path.cwd()
    if isinstance(source, dict):
        data = copy.deepcopy(source)
    elif isinstance(source, (str, os.PathLike)):
        path = Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"YAML policy file not found: {source}")
        if path in _seen:
            raise ValueError(f"Cyclic YAML policy extends: {' -> '.join(map(str, _seen + (path,)))}")
        _seen += (path,)
        base_dir = path.parent
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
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

    # nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
    # - A53 [held] An output partition index len(inputs)+o put into op_partition_map does not break
    #   the input split bookkeeping
    def resolve(self, node: IRFwOperation) -> OpPartition:
        # OpPartition (like the dim algorithm) indexes the inputs, then the outputs.
        if not 0 <= self.output < len(node.outputs()):
            raise ValueError(f"{self.ctx}: {node} ({node.signature}) has no output {self.output}")
        return OpPartition(input=len(node.inputs()) + self.output, dim=self.dim)


def _parse_partition(value: object, ctx: str) -> RulePartition:
    """Parse a rule's ``partition`` field into an internal partition descriptor.

    Mapping:
        - ``'replica'`` -> ``None``
        - ``'auto'`` -> ``'auto'``
        - ``[input, dim]`` or ``{'input': i, 'dim': d}`` -> ``OpPartition(i, d)``
        - ``{'output': o, 'dim': d}`` -> ``_OutputPartition(ctx, o, d)`` (resolved per op later)
    """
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


class _HookAction(NamedTuple):
    """Whole hook configuration ``(pre, post, meta)`` applied by a ``hook.rules`` entry."""
    pre: HookFn
    post: HookFn
    meta: Any


def _resolve_hook(value: object, ctx: str) -> HookFn:
    """Resolve a hook entry to a module-level callable or ``None`` (from ``None``, a callable, or a dotted path)."""
    if value is None:
        return None
    if callable(value):
        fn = value
    elif isinstance(value, str) and '.' in value:
        try:
            fn = load_type(value)
        except Exception as e:
            raise ValueError(f"{ctx}: cannot import hook {value!r}") from e
        if not callable(fn):
            raise ValueError(f"{ctx}: {value!r} is not callable")
    else:
        raise ValueError(f"{ctx} must be a dotted callable path, a callable, or null, got {value!r}")

    # Codegen emits hooks as `{module.__name__}.{fn.__name__}`, so only module-level functions work.
    mod = inspect.getmodule(fn)
    fn_name = getattr(fn, '__name__', None)
    if mod is None or not fn_name or getattr(mod, fn_name, None) is not fn:
        raise ValueError(f"{ctx}: hook {value!r} must be a module-level function so codegen can emit it")
    return fn


class _Rule(NamedTuple):
    ctx: str
    selector: Selector
    # partition rules: RulePartition; memory rules: MemoryMode; hook rules: _HookAction
    action: RuleAction
    # pas_config key -> required value; the rule is ignored unless all hold
    when: Dict[str, Any]


class _Propagation(NamedTuple):
    ctx: str
    # `name`, or the location of the entry, in explain and strict messages
    label: str
    # the ops whose tensor dim defines the dim to split
    seed: Selector
    # exactly one of `input` or `output` is set (matching the YAML schema)
    input: Optional[int]
    output: Optional[int]
    dim: int
    # optional region selector restricting which operators this propagation splits
    match: Optional[Selector] = None


def _parse_propagations(section: Dict[str, Any]) -> List[_Propagation]:
    """Parse and validate ``partition.propagate`` entries into ``_Propagation`` records."""
    propagations: List[_Propagation] = []
    seen_names: Set[str] = set()
    for idx, raw in enumerate(as_list(section.get('propagate'))):
        ctx = f'partition.propagate[{idx}]'
        _check_keys(raw, 'propagate', ctx)
        has_input, has_output = 'input' in raw, 'output' in raw
        if 'seed' not in raw or has_input == has_output or 'dim' not in raw:
            raise ValueError(f"{ctx} requires 'seed', 'dim' and exactly one of 'input' or 'output'")
        port = 'input' if has_input else 'output'
        index, dim = raw[port], raw['dim']
        if type(index) is not int or index < 0 or type(dim) is not int:
            raise ValueError(f"{ctx} needs a non-negative tensor index and an int dim, got {port}={index!r}, dim={dim!r}")
        if 'name' in raw:
            name = raw['name']
            if not isinstance(name, str) or not name:
                raise ValueError(f"{ctx}.name must be a non-empty string, got {name!r}")
            if name in seen_names:
                raise ValueError(f"{ctx}.name {name!r} is already used by another propagate entry")
            seen_names.add(name)
            label = f'{ctx}({name})'
        else:
            label = ctx
        match_sel: Optional[Selector] = None
        if raw.get('match') is not None:
            check_selector_kind(raw['match'], 'region', f'{ctx}.match')
            match_sel = Selector.from_dict(raw['match'], f'{ctx}.match')
        propagations.append(_Propagation(
            ctx,
            label,
            Selector.from_dict(raw['seed'], f'{ctx}.seed'),
            index if has_input else None,
            index if has_output else None,
            dim,
            match_sel,
        ))
    return propagations


def _parse_rules(section: Dict[str, Any], name: Literal['partition', 'memory', 'hook']) -> List[_Rule]:
    """Parse and validate ``partition.rules``, ``memory.rules`` or ``hook.rules`` into ``_Rule`` records."""
    rules: List[_Rule] = []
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
        action: RuleAction
        if name == 'partition':
            if 'partition' not in raw:
                raise ValueError(f"{ctx} requires 'partition'")
            action = _parse_partition(raw['partition'], f'{ctx}.partition')
        elif name == 'memory':
            mode = raw.get('mode', 'recompute')
            if mode not in ('recompute', 'offload', 'none'):
                raise ValueError(f"{ctx}.mode must be 'recompute', 'offload' or 'none', got {mode!r}")
            action = mode
        else:
            if not ({'pre', 'post'} & set(raw)):
                raise ValueError(f"{ctx} requires at least one of 'pre' or 'post'")
            pre = _resolve_hook(raw.get('pre'), f'{ctx}.pre')
            post = _resolve_hook(raw.get('post'), f'{ctx}.post')
            meta = raw.get('meta')
            action = _HookAction(pre=pre, post=post, meta=meta)
        if name == 'memory':
            # Memory rules recompute or offload whole module calls or region runs.
            check_selector_kind(raw['match'], 'region', f'{ctx}.match')
        selector = Selector.from_dict(raw['match'], f'{ctx}.match')
        rules.append(_Rule(ctx, selector, action, when))
    return rules


def _parse_counts(counts: object) -> List[List[int]]:
    """Normalize ``pipeline.counts`` to rows of non-negative ints (one row per pass over pipeline ranks)."""
    rows = counts if isinstance(counts, list) and counts and all(isinstance(r, list) for r in counts) else [counts]
    if not all(
        isinstance(r, list) and r and all(type(c) is int and c >= 0 for c in r) for r in rows
    ) or len({len(r) for r in rows}) != 1:
        raise ValueError(
            "pipeline.counts must be a list of non-negative unit counts, "
            f"or a list of equally long such lists (one per pass over the pipeline ranks), got {counts!r}"
        )
    flat = [c for r in rows for c in r]
    if len(flat) < 2:
        raise ValueError(
            f"pipeline.counts must define at least 2 stages (omit the 'pipeline' section for a single stage), got {counts!r}"
        )
    if sum(flat) == 0:
        raise ValueError(f"pipeline.counts must place at least one unit, got {counts!r}")
    if any(c == 0 for c in flat[1:-1]):
        raise ValueError(
            f"pipeline.counts may only be 0 for the first or last stage (preamble/tail), got {counts!r}"
        )
    return rows  # type: ignore[return-value]


def _first_match(
    rules: List[_Rule],
    nodes: Sequence[IRFwOperation],
    stage_of: Dict[IRFwOperation, int],
    cfg: 'ComputeConfig',
) -> Tuple[Dict[IRFwOperation, _Rule], Dict[str, int]]:
    """Map each op to the first enabled rule that selects it.

    Args:
        rules: Ordered rules to evaluate (first match wins).
        nodes: Forward operators of the graph in topological order.
        stage_of: Assigned pipeline stage id of each operator.
        cfg: ComputeConfig whose ``pas_config`` gates ``when`` conditions.

    Returns:
        ``(winner, hits)`` where ``winner`` maps each matched op to its winning ``_Rule``
        and ``hits`` maps each enabled rule's ``ctx`` to the number of ops it matched.
    """
    winner: Dict[IRFwOperation, _Rule] = {}
    hits: Dict[str, int] = {}
    for rule in rules:
        if not all(
            (bool(cfg.pas_config.get(k)) if isinstance(v, bool) else cfg.pas_config.get(k)) == v
            for k, v in rule.when.items()
        ):
            continue
        matched = rule.selector.select(nodes, stage_of)
        hits[rule.ctx] = len(matched)
        for node in matched:
            winner.setdefault(node, rule)
    return winner, hits


@dataclass(frozen=True)
class _Pipeline:
    """Parsed ``pipeline`` section: places module calls into pipeline stages."""
    unit: Selector
    counts: List[List[int]]
    colocate_repeated_calls: bool = True

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional['_Pipeline']:
        if data is None:
            return None
        _check_keys(data, 'pipeline', 'pipeline')
        if 'unit' not in data or 'counts' not in data:
            raise ValueError("pipeline requires both 'unit' and 'counts'")
        check_selector_kind(data['unit'], 'module', 'pipeline.unit')
        unit = Selector.from_dict(data['unit'], 'pipeline.unit')
        counts = _parse_counts(data['counts'])
        colocate = data.get('colocate_repeated_calls', True)
        if not isinstance(colocate, bool):
            raise ValueError(f"pipeline.colocate_repeated_calls must be true or false, got {colocate!r}")
        return cls(unit=unit, counts=counts, colocate_repeated_calls=colocate)

    def assign(
        self, nodes: Sequence[IRFwOperation], cfg: 'ComputeConfig',
    ) -> Tuple[Dict[IRFwOperation, int], int]:
        """Place module calls of ``unit`` by ``counts``, other ops by their neighbors.

        Ops before the first unit go to stage 0, ops between units follow the previous unit,
        and ops after the last unit go to the last stage,
        so the first and last stages may hold no unit at all (e.g. only embedding or loss).
        """
        counts = [c for row in self.counts for c in row]
        nstages = len(counts)
        # policies.fn reads the pipeline size from pas_config (default: one rank per stage),
        # so the rows only map to passes over the ranks when it is set to the row length.
        pp_size = cfg.pas_config.get('pipeline_size', nstages)
        if type(pp_size) is not int or pp_size < 1:
            raise ValueError(f"pas_config['pipeline_size'] must be a positive integer, got {pp_size!r}")
        if len(self.counts) > 1 and pp_size != len(self.counts[0]):
            raise ValueError(
                f"pipeline.counts has {len(self.counts[0])} counts per row (one per pipeline rank), "
                f"but pas_config['pipeline_size'] is {cfg.pas_config.get('pipeline_size')}"
            )

        calls = self.unit.group_calls(nodes)
        if len(calls) != sum(counts):
            raise ValueError(
                f"pipeline.counts places {sum(counts)} units, but pipeline.unit matched {len(calls)} module calls"
            )
        unit_stages = [s for s, c in enumerate(counts) for _ in range(c)]
        stage_of_unit_op = {n: s for call, s in zip(calls, unit_stages) for n in call}
        last_unit_op = calls[-1][-1]
        stage_of = {}
        last_stage = 0
        for node in nodes:
            stage = stage_of_unit_op.get(node, last_stage)
            stage_of[node] = stage
            # Ops after the last unit (tail, e.g. CE/MTP) belong to the final stage,
            # which may have count 0.
            last_stage = nstages - 1 if node is last_unit_op else stage

        # policies.fn needs consecutive non-empty stages.
        # Only the first and last stages can get ops without units (preamble and tail).
        empty = sorted(set(range(nstages)) - set(stage_of.values()))
        if empty:
            raise ValueError(f"pipeline.counts leaves empty pipeline stages {empty}: {self.counts}")

        if self.colocate_repeated_calls:
            # A module called in stages on different ranks needs its parameters on all of them:
            # policies.fn then keeps them on the first stage and sends them to the others as activations.
            ranks: Dict[Optional[str], Set[int]] = {}
            for call, call_stage in zip(calls, unit_stages):
                ranks.setdefault(self.unit.call_key(call[0]).fqn, set()).add(call_stage % pp_size)
            spread = {fqn: sorted(r) for fqn, r in ranks.items() if len(r) > 1}
            if spread:
                raise ValueError(
                    f"pipeline.counts runs repeated calls of a module on different pipeline ranks "
                    f"(module: ranks, pipeline size {pp_size}): {spread}. "
                    "Change pipeline.counts, or set pipeline.colocate_repeated_calls: false to allow it."
                )
        return stage_of, pp_size


class _PartitionResult(NamedTuple):
    """Output of ``_Partition.assign``."""
    # op -> assigned partition (OpPartition, None for replica, or 'auto')
    partitions: Dict[IRFwOperation, PartitionSpec]
    # rule ctx or propagation label -> number of ops it covered
    hits: Dict[str, int]
    # propagation label -> number of distinct seed dimension value_ids collected
    seed_dims: Dict[str, int]
    # signature -> count of ops consuming a propagated dim (in scope) that were not split along it
    unsplit: Dict[str, int]


@dataclass(frozen=True)
class _Partition:
    """Parsed ``partition`` section: assigns tensor partitions via rules, propagation, and default."""
    default: Literal['auto', 'replica']
    propagations: List[_Propagation]
    rules: List[_Rule]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> '_Partition':
        _check_keys(data, 'partition', 'partition')
        default = data.get('default', 'auto')
        if default not in ('auto', 'replica'):
            raise ValueError(f"partition.default must be 'auto' or 'replica', got {default!r}")
        return cls(
            default=default,
            propagations=_parse_propagations(data),
            rules=_parse_rules(data, 'partition'),
        )

    def assign(
        self,
        nodes: Sequence[IRFwOperation],
        stage_of: Dict[IRFwOperation, int],
        tp_size: int,
        cfg: 'ComputeConfig',
    ) -> _PartitionResult:
        """Partition each op by its first matching rule, else along the first propagated dim it has, else by default.

        Args:
            nodes: Forward operators of the graph in topological order.
            stage_of: Assigned pipeline stage id of each operator.
            tp_size: Number of tensor-parallel devices per pipeline stage.
            cfg: ComputeConfig whose ``pas_config`` gates ``when`` conditions.

        Returns:
            ``_PartitionResult(partitions, hits, seed_dims, unsplit)``.
        """
        winner, hits = _first_match(self.rules, nodes, stage_of, cfg)
        if tp_size == 1:
            # Nothing is partitioned, so propagation seeds are not needed (nor validated).
            return _PartitionResult({n: None for n in nodes}, hits, {}, {})
        dims: PropagatedDims = [
            (
                p.label,
                self._seed_dims(p, nodes, stage_of),
                set(p.match.select(nodes, stage_of)) if p.match is not None else None,
            )
            for p in self.propagations
        ]
        seed_dims: Dict[str, int] = {}
        for label, value_ids, _ in dims:
            hits[label], seed_dims[label] = 0, len(value_ids)
        default: PartitionSpec = None if self.default == 'replica' else 'auto'
        partitions: Dict[IRFwOperation, PartitionSpec] = {}
        unsplit: Dict[str, int] = {}
        for node in nodes:
            # rule match
            if node in winner:
                partitions[node] = self._rule_partition(winner[node], node, tp_size)
                continue

            # propagate match
            split = first_or(
                (
                    (label, p)
                    for label, value_ids, scope in dims
                    if scope is None or node in scope
                    for p in self._partitions_along(node, value_ids, tp_size)
                ),
            )
            if split is not None:
                hits[split[0]] += 1
                partitions[node] = split[1]
            else:
                # fall back to default
                partitions[node] = default
                if self._has_propagated_dim(node, dims):
                    unsplit[node.signature] = unsplit.get(node.signature, 0) + 1
        return _PartitionResult(partitions, hits, seed_dims, unsplit)

    @staticmethod
    def _rule_partition(rule: _Rule, node: IRFwOperation, tp_size: int) -> PartitionSpec:
        """Resolve and validate a matched partition rule's action for ``node``."""
        action = rule.action
        if not isinstance(action, (OpPartition, _OutputPartition)):
            return action  # type: ignore[return-value]
        # Otherwise `fn` rejects the op without naming the rule that selected it.
        if not isinstance(node, IRDimops):
            raise ValueError(
                f"{rule.ctx}: {node} ({node.signature}) cannot be split as it is not a dimension operator; "
                f"narrow the rule's match, e.g. with 'signature'"
            )
        part = action.resolve(node) if isinstance(action, _OutputPartition) else action
        tensors = node.inputs() + node.outputs()
        tensor = tensors[part.input] if 0 <= part.input < len(tensors) else None
        if (
            not isinstance(tensor, IRSubTensor)
            or not -len(tensor.shape) <= part.dim < len(tensor.shape)
            or not node.algorithm('dim').satisfy(idx=part.input, dim=part.dim, num=tp_size)
        ):
            raise ValueError(
                f"{rule.ctx}: {node} ({node.signature}) cannot be split with {part} over {tp_size} devices"
            )
        # Normalize negative dim so DimSplitEinops.infer matches custom TransformRule dims (which are non-negative).
        dim = part.dim if part.dim >= 0 else part.dim + len(tensor.shape)
        return OpPartition(input=part.input, dim=dim)

    @staticmethod
    def _has_propagated_dim(node: IRFwOperation, dims: PropagatedDims) -> bool:
        """Whether a (partitionable) op consumes a propagated dim within that propagation's scope."""
        return not isinstance(node, IRPyFunc) and any(
            track.value_id in value_ids
            for _, value_ids, scope in dims
            if scope is None or node in scope
            for tensor in node.inputs() if isinstance(tensor, IRSubTensor)
            for track in tensor.dim_tracks
        )

    @staticmethod
    def _seed_dims(
        propagation: _Propagation,
        nodes: Sequence[IRFwOperation],
        stage_of: Dict[IRFwOperation, int],
    ) -> Set[int]:
        """Value ids of the seed tensor dims.

        Ops tag every tensor dim with a value track,
        and annotations give dims that must have the same length (e.g. ``l`` in ``l h -> l h``) the same track,
        so these ids follow the seed dim through the graph, e.g. the token dim through all layers.
        """
        seeds = propagation.seed.select(nodes, stage_of)
        value_ids: Set[int] = set()
        for node in seeds:
            if propagation.input is not None:
                tensors, index = node.inputs(), propagation.input
            else:
                assert propagation.output is not None
                tensors, index = node.outputs(), propagation.output
            tensor = tensors[index] if index < len(tensors) else None
            if isinstance(tensor, IRSubTensor) and -len(tensor.shape) <= propagation.dim < len(tensor.shape):
                value_ids.add(tensor.dim_tracks[propagation.dim].value_id)
        if not value_ids:
            port = 'input' if propagation.input is not None else 'output'
            index = propagation.input if propagation.input is not None else propagation.output
            raise ValueError(
                f"{propagation.ctx}.seed selects no operator with a tensor {port} {index} "
                f"that has dim {propagation.dim}"
            )
        return value_ids

    @staticmethod
    def _partitions_along(
        node: IRFwOperation, value_ids: Set[int], tp_size: int,
    ) -> Iterator[OpPartition]:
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


@dataclass(frozen=True)
class _Memory:
    """Parsed ``memory`` section: assigns recompute and CPU-offload group ids."""
    rules: List[_Rule]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> '_Memory':
        _check_keys(data, 'memory', 'memory')
        return cls(rules=_parse_rules(data, 'memory'))

    def assign(
        self,
        nodes: Sequence[IRFwOperation],
        stage_of: Dict[IRFwOperation, int],
        cfg: 'ComputeConfig',
    ) -> Tuple[Dict[IRFwOperation, int], Dict[IRFwOperation, int], Dict[str, int]]:
        """Make one group of each run (module call or region run) that a rule selects, split at stage boundaries.

        Hooked ops are recomputed as well: the generated code skips hooks in the replay (see ``call_hook``).

        Returns:
            ``(recompute_ids, offload_ids, hits)`` mapping ops to group ids and enabled rule ``ctx`` to hit counts.
        """
        winner, hits = _first_match(self.rules, nodes, stage_of, cfg)
        ids: Dict[str, Dict[IRFwOperation, int]] = {'recompute': {}, 'offload': {}}
        ngroups = {'recompute': 0, 'offload': 0}
        prev = None
        for node in nodes:
            rule = winner.get(node)
            mode = rule.action if rule else 'none'
            if mode == 'none':
                prev = None
                continue
            assert isinstance(mode, str) and rule is not None
            key = (rule.ctx, stage_of[node], rule.selector.call_key(node))
            if key != prev:
                ngroups[mode] += 1
                prev = key
            ids[mode][node] = ngroups[mode] - 1
        return ids['recompute'], ids['offload'], hits


@dataclass(frozen=True)
class _Hook:
    """Parsed ``hook`` section: attaches ``pre_hook``, ``post_hook``, and ``hook_meta`` to operators."""
    rules: List[_Rule]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> '_Hook':
        _check_keys(data, 'hook', 'hook')
        return cls(rules=_parse_rules(data, 'hook'))

    def assign(
        self,
        nodes: Sequence[IRFwOperation],
        stage_of: Dict[IRFwOperation, int],
        cfg: 'ComputeConfig',
    ) -> Tuple[Dict[IRFwOperation, Tuple[HookFn, HookFn, Any]], Dict[str, int]]:
        """Assign ``(pre_hook, post_hook, hook_meta)`` per op by first matching hook rule.

        A winning rule replaces ``(pre_hook, post_hook, hook_meta)`` as a whole;
        if ``node`` already had any hook/meta attached, a warning is logged.
        Unmatched ops keep whatever hook/meta was already on ``node``.

        Returns:
            ``(hooks, hits)`` mapping each op to ``(pre_hook, post_hook, hook_meta)`` and enabled rule ``ctx`` to hit counts.
        """
        winner, hits = _first_match(self.rules, nodes, stage_of, cfg)
        hooks: Dict[IRFwOperation, Tuple[HookFn, HookFn, Any]] = {}
        for node in nodes:
            existing = (
                getattr(node, 'pre_hook', None),
                getattr(node, 'post_hook', None),
                getattr(node, 'hook_meta', None),
            )
            if node in winner:
                rule = winner[node]
                action = rule.action
                assert isinstance(action, _HookAction)
                if any(v is not None for v in existing):
                    _logger.warning(f"{rule.ctx} overrides existing hook configuration on {node} ({node.signature})")
                hooks[node] = (action.pre, action.post, action.meta)
            else:
                hooks[node] = existing
        return hooks, hits


class YamlPolicy:
    """A parsed YAML policy; call it as a ``policies.fn`` policy: ``policy(graph, cfg) -> List[OpPlan]``."""

    def __init__(self, source: PolicySource, *, explain: Optional[bool] = None):
        spec = load_spec(source)
        version = spec.get('version', 1)
        if version != 1:
            raise ValueError(f"Unsupported YAML policy version {version!r}, expected 1")
        self.strict = bool(spec.get('strict', False))
        self.explain = bool(spec.get('explain', False)) if explain is None else explain

        self.pipeline = _Pipeline.from_dict(spec.get('pipeline'))
        self.partition = _Partition.from_dict(spec.get('partition') or {})
        self.memory = _Memory.from_dict(spec.get('memory') or {})
        self.hook = _Hook.from_dict(spec.get('hook') or {})

    def __call__(self, graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
        """Compile this policy against ``graph`` and ``cfg`` into one ``OpPlan`` per forward operator."""
        nodes = get_pas_ops(graph)
        stage_of, pp_size = self.pipeline.assign(nodes, cfg) if self.pipeline is not None else ({n: 0 for n in nodes}, 1)
        if cfg.plan_ngpus % pp_size:
            raise ValueError(f"plan_ngpus {cfg.plan_ngpus} is not divisible by the pipeline size {pp_size}")
        tp_size = cfg.plan_ngpus // pp_size

        part_res = self.partition.assign(nodes, stage_of, tp_size, cfg)
        recompute_ids, offload_ids, mem_hits = self.memory.assign(nodes, stage_of, cfg)
        hooks, hook_hits = self.hook.assign(nodes, stage_of, cfg)
        # rule or propagation -> number of ops it covered
        hits: Dict[str, int] = {**part_res.hits, **mem_hits, **hook_hits}

        if self.strict and any(n == 0 for n in hits.values()):
            raise ValueError(
                f"YAML policy rules or propagations cover no operator: {[c for c, n in hits.items() if n == 0]}"
            )
        if self.explain:
            _logger.info(self._explain(
                nodes, stage_of, pp_size, tp_size, hits, part_res.seed_dims, part_res.partitions, part_res.unsplit,
                recompute_ids, offload_ids, hooks,
            ))

        return [
            OpPlan(
                op=node,
                stage_id=stage_of[node],
                partition=part_res.partitions[node],
                recompute_id=recompute_ids.get(node, -1),
                offload_id=offload_ids.get(node, -1),
                pre_hook=hooks[node][0],
                post_hook=hooks[node][1],
                hook_meta=hooks[node][2],
            )
            for node in nodes
        ]

    @staticmethod
    def _explain(
        nodes: Sequence[IRFwOperation],
        stage_of: Dict[IRFwOperation, int],
        pp_size: int,
        tp_size: int,
        hits: Dict[str, int],
        seed_dims: Dict[str, int],
        partitions: Dict[IRFwOperation, PartitionSpec],
        unsplit: Dict[str, int],
        recompute_ids: Dict[IRFwOperation, int],
        offload_ids: Dict[IRFwOperation, int],
        hooks: Dict[IRFwOperation, Tuple[HookFn, HookFn, Any]],
    ) -> str:
        """Format a multi-line summary of stage placement, rule/propagation hits, partitions, memory groups, and hooks."""
        nstages = max(stage_of.values(), default=0) + 1
        per_stage = Counter(stage_of.values())
        decided = Counter(
            'replica' if p is None else 'auto' if p == 'auto' else f'[{p.input}, {p.dim}]'
            for p in partitions.values()
        )
        n_pre = sum(1 for pre, _, _ in hooks.values() if pre is not None)
        n_post = sum(1 for _, post, _ in hooks.values() if post is not None)
        def _section(title: str, items: Sequence[Tuple[str, int]]) -> List[str]:
            if not items:
                return [f'  {title}: none']
            return [f'  {title}:', *(f'    {k}: {v}' for k, v in items)]

        return '\n'.join([
            f"YAML policy: {len(nodes)} ops, {nstages} stages, pipeline size {pp_size}, tensor parallel size {tp_size}",
            '  ops per stage: ' + ', '.join(str(per_stage[s]) for s in range(nstages)),
            *_section('ops per rule or propagation', list(hits.items())),
            # A seed that selects too many ops pulls in unrelated dims.
            *_section('dims per propagation seed', list(seed_dims.items())),
            *_section('partitions', sorted(decided.items())),
            # Where a propagated dim stops (e.g. no splittable annotation or indivisible dim),
            # a rule or another propagation may be needed.
            *_section('not split despite a propagated dim', sorted(unsplit.items(), key=lambda kv: -kv[1])),
            f"  recompute: {len(set(recompute_ids.values()))} groups ({len(recompute_ids)} ops); "
            f"offload: {len(set(offload_ids.values()))} groups ({len(offload_ids)} ops)",
            f"  hooks: pre={n_pre}, post={n_post}",
        ])


def from_yaml(source: PolicySource, *, explain: Optional[bool] = None) -> YamlPolicy:
    """Create a ``policies.fn`` policy from a YAML file path or mapping."""
    return YamlPolicy(source, explain=explain)


def pas_yaml(graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
    """Predefined policy ``'yaml'``: run the YAML policy given by ``pas_config['spec']`` (path or mapping)."""
    source = cfg.pas_config.get('spec')
    if source is None:
        raise ValueError("pas_policy='yaml' requires pas_config['spec'] (a YAML policy path or mapping)")
    return YamlPolicy(source)(graph, cfg)
