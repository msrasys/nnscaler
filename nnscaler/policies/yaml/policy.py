#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TYPE_CHECKING, Union

import yaml

from nnscaler.graph import IRGraph
from nnscaler.policies.fn import OpPartition, OpPlan
from nnscaler.policies.yaml.planner import (
    MemoryRule,
    PipelineSpec,
    PolicySpec,
    TensorRule,
    TensorSpec,
    build_op_plans,
)
from nnscaler.policies.yaml.selector import NodeSelector

if TYPE_CHECKING:
    from nnscaler.parallel import ComputeConfig


_TOP_KEYS = frozenset({'version', 'extends', 'pipeline', 'tensor', 'memory', 'preserve_hooks', 'explain'})
_PIPELINE_KEYS = frozenset({'unit', 'counts', 'boundaries', 'non_unit', 'check'})
_NON_UNIT_KEYS = frozenset({'between', 'tail'})
_CHECK_KEYS = frozenset({'shared_module_same_rank'})
_TENSOR_KEYS = frozenset({'rules', 'propagate', 'intra_stage_only', 'skip_dynamic_dims', 'strict'})
_TENSOR_RULE_KEYS = frozenset({'match', 'partition', 'allowed', 'optional'})
_MEMORY_RULE_KEYS = frozenset({'match', 'mode', 'group_by', 'skip_hooked', 'allow_hooks', 'optional'})


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _check_keys(data: Any, allowed: frozenset, ctx: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")


def _check_choice(val: Any, choices: Sequence[str], ctx: str) -> Any:
    if val not in choices:
        raise ValueError(f"{ctx} must be one of {list(choices)}, got {val!r}")
    return val


def _parse_partition(val: Any, ctx: str) -> Union[OpPartition, str]:
    if val is None or val == 'replica':
        return 'replica'
    if isinstance(val, OpPartition):
        return val
    if isinstance(val, (list, tuple)):
        if len(val) == 2 and _is_int(val[0]) and _is_int(val[1]):
            return OpPartition(input=val[0], dim=val[1])
        raise ValueError(f"{ctx} compact partition must be [input, dim] of two ints, got {val!r}")
    if isinstance(val, dict):
        _check_keys(val, frozenset({'input', 'dim'}), ctx)
        if 'input' not in val or 'dim' not in val or not (_is_int(val['input']) and _is_int(val['dim'])):
            raise ValueError(f"{ctx} requires integer 'input' and 'dim', got {val!r}")
        return OpPartition(input=val['input'], dim=val['dim'])
    raise ValueError(f"Invalid partition value in {ctx}: {val!r}")


def _parse_pipeline(data: Dict[str, Any]) -> PipelineSpec:
    _check_keys(data, _PIPELINE_KEYS, 'pipeline')
    unit = NodeSelector.from_dict(data['unit']) if data.get('unit') is not None else None
    boundaries = (
        [NodeSelector.from_dict(b) for b in data['boundaries']]
        if data.get('boundaries') is not None
        else None
    )

    between, tail = 'follow_prev', 'last_stage'
    if data.get('non_unit') is not None:
        non_unit = data['non_unit']
        _check_keys(non_unit, _NON_UNIT_KEYS, 'pipeline.non_unit')
        between = _check_choice(non_unit.get('between', between), ('follow_prev', 'follow_next'), 'pipeline.non_unit.between')
        tail = _check_choice(non_unit.get('tail', tail), ('last_stage', 'follow_prev'), 'pipeline.non_unit.tail')

    check_same_rank = False
    if data.get('check') is not None:
        _check_keys(data['check'], _CHECK_KEYS, 'pipeline.check')
        check_same_rank = bool(data['check'].get('shared_module_same_rank', False))

    return PipelineSpec(
        unit=unit,
        counts=data.get('counts'),
        boundaries=boundaries,
        between=between,  # type: ignore[arg-type]
        tail=tail,  # type: ignore[arg-type]
        check_shared_module_same_rank=check_same_rank,
    )


def _parse_tensor(data: Dict[str, Any]) -> TensorSpec:
    _check_keys(data, _TENSOR_KEYS, 'tensor')
    propagate = _check_choice(data.get('propagate', 'bidirectional_min_comm'), ('bidirectional_min_comm', 'none'), 'tensor.propagate')

    raw_rules = data.get('rules', [])
    if not isinstance(raw_rules, list):
        raise ValueError(f"tensor.rules must be a list, got {type(raw_rules).__name__}")

    rules: List[TensorRule] = []
    for idx, item in enumerate(raw_rules):
        ctx = f"tensor.rules[{idx}]"
        _check_keys(item, _TENSOR_RULE_KEYS, ctx)
        if 'match' not in item:
            raise ValueError(f"{ctx} requires 'match'")
        has_part, has_allowed = ('partition' in item), ('allowed' in item)
        if has_part == has_allowed:
            raise ValueError(f"{ctx} must specify exactly one of 'partition' or 'allowed'")

        partition = _parse_partition(item['partition'], f"{ctx}.partition") if has_part else None
        allowed = None
        if has_allowed:
            if not isinstance(item['allowed'], list) or not item['allowed']:
                raise ValueError(f"{ctx}.allowed must be a non-empty list")
            allowed = [_parse_partition(a, f"{ctx}.allowed[{j}]") for j, a in enumerate(item['allowed'])]

        rules.append(
            TensorRule(
                match=NodeSelector.from_dict(item['match']),
                partition=partition,  # type: ignore[arg-type]
                allowed=allowed,  # type: ignore[arg-type]
                optional=bool(item['optional']) if item.get('optional') is not None else None,
            )
        )

    return TensorSpec(
        rules=rules,
        propagate=propagate,  # type: ignore[arg-type]
        intra_stage_only=bool(data.get('intra_stage_only', True)),
        skip_dynamic_dims=bool(data.get('skip_dynamic_dims', True)),
        strict=bool(data.get('strict', True)),
    )


def _parse_memory(data: Any) -> List[MemoryRule]:
    if not isinstance(data, list):
        raise ValueError(f"memory must be a list of rules, got {type(data).__name__}")
    rules: List[MemoryRule] = []
    for idx, item in enumerate(data):
        ctx = f"memory[{idx}]"
        _check_keys(item, _MEMORY_RULE_KEYS, ctx)
        if 'match' not in item:
            raise ValueError(f"{ctx} requires 'match'")
        mode = _check_choice(item.get('mode', 'recompute'), ('recompute', 'offload', 'none'), f"{ctx}.mode")
        group_by = _check_choice(item.get('group_by', 'module_call'), ('module_call', 'rule', 'stage'), f"{ctx}.group_by")
        raw_hooks = item.get('allow_hooks', ())
        if isinstance(raw_hooks, str):
            allow_hooks = (raw_hooks,)
        elif isinstance(raw_hooks, (list, tuple)):
            allow_hooks = tuple(str(h) for h in raw_hooks)
        else:
            raise ValueError(f"{ctx}.allow_hooks must be a string or list of strings, got {type(raw_hooks).__name__}")
        rules.append(
            MemoryRule(
                match=NodeSelector.from_dict(item['match']),
                mode=mode,  # type: ignore[arg-type]
                group_by=group_by,  # type: ignore[arg-type]
                skip_hooked=bool(item.get('skip_hooked', True)),
                allow_hooks=allow_hooks,
                optional=bool(item.get('optional', False)),
            )
        )
    return rules


def _merge_raw_spec(base: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, val in child.items():
        if key == 'extends':
            continue
        if key == 'tensor' and isinstance(val, dict) and isinstance(merged.get('tensor'), dict):
            base_t = dict(merged['tensor'])
            merged_rules = list(base_t.get('rules', [])) + list(val.get('rules', []))
            base_t.update(val)
            base_t['rules'] = merged_rules
            merged['tensor'] = base_t
        elif key == 'memory' and isinstance(val, list) and isinstance(merged.get('memory'), list):
            merged['memory'] = list(merged['memory']) + list(val)
        else:
            merged[key] = val
    return merged


def _load_raw_with_extends(
    source: Union[str, Path, Dict[str, Any]],
    *,
    base_dir: Optional[Path] = None,
    visited: Optional[set] = None,
) -> Dict[str, Any]:
    visited = set() if visited is None else visited
    cur_dir = base_dir
    path_to_load: Optional[Path] = None

    if isinstance(source, Path):
        path_to_load = source
    elif isinstance(source, str) and '\n' not in source and Path(source).is_file():
        path_to_load = Path(source)

    if path_to_load is not None:
        resolved = path_to_load.resolve()
        if resolved in visited:
            raise ValueError(f"Cyclic YAML extends detected: {resolved}")
        visited = visited | {resolved}
        cur_dir = resolved.parent
        with resolved.open('r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
    elif isinstance(source, str):
        data = yaml.safe_load(source)
    elif isinstance(source, dict):
        data = dict(source)
    else:
        raise TypeError(f"Unsupported policy spec source type: {type(source).__name__}")

    data = {} if data is None else data
    _check_keys(data, _TOP_KEYS, 'policy spec')

    raw_extends = data.get('extends')
    if not raw_extends:
        return data

    ext_list = [raw_extends] if isinstance(raw_extends, (str, Path)) else list(raw_extends)
    merged: Dict[str, Any] = {}
    for ext in ext_list:
        ext_path = Path(ext)
        if not ext_path.is_absolute() and cur_dir is not None:
            ext_path = cur_dir / ext_path
        if not ext_path.is_file():
            raise FileNotFoundError(f"Extended YAML policy file not found: {ext_path}")
        merged = _merge_raw_spec(merged, _load_raw_with_extends(ext_path, base_dir=ext_path.parent, visited=visited))

    return _merge_raw_spec(merged, data)


def load_policy_spec(source: Union[str, Path, Dict[str, Any], PolicySpec]) -> PolicySpec:
    """Load and validate a ``PolicySpec`` from a YAML path, YAML string, dict, or PolicySpec."""
    if isinstance(source, PolicySpec):
        return source

    data = _load_raw_with_extends(source)
    version = data.get('version', 1)
    if version != 1:
        raise ValueError(f"Unsupported policy spec version: {version!r} (expected 1)")

    return PolicySpec(
        version=version,
        pipeline=_parse_pipeline(data['pipeline']) if data.get('pipeline') is not None else None,
        tensor=_parse_tensor(data['tensor']) if data.get('tensor') is not None else None,
        memory=_parse_memory(data['memory']) if data.get('memory') is not None else [],
        preserve_hooks=bool(data.get('preserve_hooks', True)),
        explain=bool(data.get('explain', False)),
    )


def from_yaml(
    source: Union[str, Path, Dict[str, Any], PolicySpec],
    *,
    explain: Optional[bool] = None,
) -> Callable[[IRGraph, 'ComputeConfig'], List[OpPlan]]:
    """Create a callable policy returning ``List[OpPlan]`` from a YAML spec."""
    spec = load_policy_spec(source)
    if explain is not None:
        spec.explain = explain

    def _yaml_policy(graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
        plans, _ = build_op_plans(graph, cfg, spec)
        return plans

    return _yaml_policy


def pas_yaml(graph: IRGraph, cfg: 'ComputeConfig') -> List[OpPlan]:
    """Predefined declarative YAML policy (`pas_policy='yaml'`)."""
    pas_cfg = cfg.pas_config
    has_plan = pas_cfg.get('plan') is not None
    has_path = bool(pas_cfg.get('plan_path'))
    if has_plan == has_path:
        raise ValueError("pas_yaml requires exactly one of pas_config['plan'] or pas_config['plan_path']")
    spec = load_policy_spec(pas_cfg['plan'] if has_plan else Path(pas_cfg['plan_path']))
    if 'explain' in pas_cfg:
        spec.explain = bool(pas_cfg['explain'])
    plans, _ = build_op_plans(graph, cfg, spec)
    return plans
