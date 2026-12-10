#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.utils import first_or, load_type


_ALLOWED_SELECTOR_KEYS = frozenset({
    'module_type',
    'include_subclass',
    'module_path',
    'signature',
    'input_param',
    'calls',
    'stages',
    'any_of',
    'exclude',
})


def _compile_segment_glob(pattern: str, sep: str = '.') -> re.Pattern:
    """Compile a dot-segmented glob (`*` within segment, `**` across segments, `?` single char)."""
    if not pattern:
        return re.compile(r'^$')

    parts: List[str] = ['^']
    i, n, esc_sep = 0, len(pattern), re.escape(sep)
    while i < n:
        if pattern[i:i + 2] == '**':
            if i + 2 < n and pattern[i + 2] == sep:
                parts.append(f'(?:.*{esc_sep})?')
                i += 3
            elif i > 0 and pattern[i - 1] == sep and parts[-1] == esc_sep:
                parts.pop()
                parts.append(f'(?:{esc_sep}.*)?')
                i += 2
            else:
                parts.append('.*')
                i += 2
        elif pattern[i] == '*':
            parts.append(f'[^{esc_sep}]*')
            i += 1
        elif pattern[i] == '?':
            parts.append(f'[^{esc_sep}]')
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    parts.append('$')
    return re.compile(''.join(parts))


def _compile_signature_glob(pattern: str) -> re.Pattern:
    """Compile a wildcard pattern (`*` crosses dots, plain names require exact match)."""
    return re.compile(fnmatch.translate(pattern))


def _as_tuple(val: Any) -> Tuple[Any, ...]:
    if val is None:
        return ()
    return tuple(val) if isinstance(val, (list, tuple)) else (val,)


def _parse_items(
    raw: Any,
    item_cls: Type[Any],
    parser: Callable[[Dict[str, Any]], Any],
    ctx: str,
    *,
    allow_single: bool = True,
    require_non_empty: bool = False,
) -> Tuple[Any, ...]:
    if raw is None:
        return ()
    if allow_single and isinstance(raw, (dict, item_cls)):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        if require_non_empty and not raw:
            raise ValueError(f"{ctx} must be a non-empty list")
        items = list(raw)
    else:
        raise ValueError(f"{ctx} has invalid type {type(raw).__name__}")
    return tuple(item if isinstance(item, item_cls) else parser(item) for item in items)


@dataclass(frozen=True)
class InputParamSpec:
    """Match an operator input that is a parameter whose name matches ``name``."""
    input: int
    name: str
    _regex: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.input, bool) or not isinstance(self.input, int) or self.input < 0:
            raise ValueError(f"input_param.input must be a non-negative int, got {self.input!r}")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"input_param.name must be a non-empty string, got {self.name!r}")
        object.__setattr__(self, '_regex', _compile_segment_glob(self.name, sep='.'))

    def matches(self, node: IRFwOperation) -> bool:
        inputs = node.inputs()
        if self.input >= len(inputs):
            return False
        tensor = inputs[self.input]
        return isinstance(tensor, IRSubTensor) and tensor.is_param() and bool(self._regex.match(tensor.name or ''))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InputParamSpec':
        if not isinstance(data, dict):
            raise ValueError(f"input_param must be a mapping, got {type(data).__name__}")
        unknown = set(data.keys()) - {'input', 'name'}
        if unknown:
            raise ValueError(f"Unknown keys in input_param: {sorted(unknown)}")
        if 'input' not in data or 'name' not in data:
            raise ValueError("input_param requires both 'input' and 'name'")
        return cls(input=data['input'], name=data['name'])


def _match_module_type(mod_cls: Type[Any], target: Union[str, Type[Any]], include_subclass: bool) -> bool:
    if not isinstance(mod_cls, type):
        return False
    if isinstance(target, type):
        return issubclass(mod_cls, target) if include_subclass else mod_cls is target

    classes = mod_cls.__mro__ if include_subclass else (mod_cls,)
    if '.' not in target:
        return any(cls.__name__ == target for cls in classes)

    if any(f"{cls.__module__}.{cls.__qualname__}" == target for cls in classes):
        return True
    if include_subclass:
        try:
            loaded = load_type(target)
            return isinstance(loaded, type) and issubclass(mod_cls, loaded)
        except Exception:
            return False
    return False


def _parse_bound(token: str, total: int, default: int) -> int:
    token = token.strip()
    if not token:
        return default
    if token.endswith('%'):
        pct = float(token[:-1])
        if pct < 0 or pct > 100:
            raise ValueError(f"Percentage bound must be within 0%..100%, got {token!r}")
        return int(math.floor(total * pct / 100.0))
    return int(token)


def _resolve_call_indices(calls_spec: Union[int, str, Sequence[Union[int, str]]], total: int) -> set[int]:
    """Resolve ``calls`` spec into a set of 0-based invocation indices in ``[0, total)``."""
    if total == 0:
        return set()

    def _resolve_one(item: Union[int, str]) -> set[int]:
        if isinstance(item, bool):
            raise ValueError(f"Invalid call selector value: {item!r}")
        if isinstance(item, int):
            idx = item if item >= 0 else total + item
            return {idx} if 0 <= idx < total else set()
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Unsupported call selector item: {item!r}")

        text = item.strip()
        if text.endswith('%') and ':' not in text and '..' not in text:
            pct = float(text[:-1])
            if pct < 0 or pct > 100:
                raise ValueError(f"Percentage must be within 0%..100%, got {text!r}")
            return set() if pct == 0 else set(range(min(max(1, int(math.floor(total * pct / 100.0))), total)))

        if ':' in text:
            parts = text.split(':')
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid slice syntax in calls: {text!r}")
            start = _parse_bound(parts[0], total, 0)
            stop = _parse_bound(parts[1], total, total)
            step = int(parts[2].strip()) if len(parts) == 3 and parts[2].strip() else 1
            return set(range(*slice(start, stop, step).indices(total)))

        if '..' in text:
            parts = text.split('..')
            if len(parts) != 2:
                raise ValueError(f"Invalid range syntax in calls: {text!r}")
            left, right = parts[0].strip(), parts[1].strip()
            if left.endswith('%') or right.endswith('%'):
                return set(range(max(0, _parse_bound(left, total, 0)), min(total, _parse_bound(right, total, total))))
            start = int(left) if left else 0
            end = int(right) if right else total - 1
            start = start + total if start < 0 else start
            end = end + total if end < 0 else end
            return set(range(max(0, start), min(total, end + 1)))

        idx = int(text)
        idx = idx + total if idx < 0 else idx
        return {idx} if 0 <= idx < total else set()

    result: set[int] = set()
    for item in _as_tuple(calls_spec):
        result.update(_resolve_one(item))
    return result


def _resolve_stage_set(stages_spec: Union[int, str, Sequence[Union[int, str]]]) -> set[int]:
    result: set[int] = set()
    for item in _as_tuple(stages_spec):
        if isinstance(item, bool):
            raise ValueError(f"Invalid stage selector value: {item!r}")
        if isinstance(item, int):
            result.add(item)
        elif isinstance(item, str):
            text = item.strip()
            if '..' in text:
                lo, hi = text.split('..', 1)
                result.update(range(int(lo.strip()), int(hi.strip()) + 1))
            elif ':' in text:
                lo, hi = text.split(':', 1)
                result.update(range(int(lo.strip()), int(hi.strip())))
            else:
                result.add(int(text))
        else:
            raise ValueError(f"Unsupported stage selector item: {item!r}")
    return result


@dataclass(frozen=True)
class NodeSelector:
    """Declarative matcher for forward IR operators in an IRGraph."""
    module_type: Tuple[Union[str, Type[Any]], ...] = ()
    include_subclass: bool = False
    module_path: Tuple[str, ...] = ()
    signature: Tuple[str, ...] = ()
    input_param: Tuple[InputParamSpec, ...] = ()
    calls: Optional[Union[int, str, Tuple[Union[int, str], ...]]] = None
    stages: Optional[Tuple[Union[int, str], ...]] = None
    any_of: Tuple['NodeSelector', ...] = ()
    exclude: Tuple['NodeSelector', ...] = ()

    _path_regexes: Tuple[re.Pattern, ...] = field(init=False, repr=False, compare=False)
    _sig_regexes: Tuple[re.Pattern, ...] = field(init=False, repr=False, compare=False)
    _stage_set: Optional[frozenset[int]] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, '_path_regexes', tuple(_compile_segment_glob(p) for p in self.module_path))
        object.__setattr__(self, '_sig_regexes', tuple(_compile_signature_glob(s) for s in self.signature))
        stage_set = frozenset(_resolve_stage_set(self.stages)) if self.stages is not None else None
        object.__setattr__(self, '_stage_set', stage_set)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NodeSelector':
        if not isinstance(data, dict):
            raise ValueError(f"Selector must be a mapping, got {type(data).__name__}")
        unknown = set(data.keys()) - _ALLOWED_SELECTOR_KEYS
        if unknown:
            raise ValueError(f"Unknown selector keys: {sorted(unknown)}")

        raw_calls = data.get('calls')
        raw_stages = data.get('stages')
        return cls(
            module_type=_as_tuple(data.get('module_type')),
            include_subclass=bool(data.get('include_subclass', False)),
            module_path=tuple(str(p) for p in _as_tuple(data.get('module_path'))),
            signature=tuple(str(s) for s in _as_tuple(data.get('signature'))),
            input_param=_parse_items(data.get('input_param'), InputParamSpec, InputParamSpec.from_dict, 'input_param'),
            calls=tuple(raw_calls) if isinstance(raw_calls, list) else raw_calls,
            stages=_as_tuple(raw_stages) if raw_stages is not None else None,
            any_of=_parse_items(
                data.get('any_of'), cls, cls.from_dict, 'any_of', allow_single=False, require_non_empty=True
            ),
            exclude=_parse_items(data.get('exclude'), cls, cls.from_dict, 'exclude'),
        )

    def matched_module_fqn(self, node: IRFwOperation) -> Optional[str]:
        """Return the outermost matching module FQN in ``node.module_stack``."""
        stack = node.module_stack or {}
        if self.module_type:
            return first_or(
                (
                    f for f, mod_cls in stack.items()
                    if any(_match_module_type(mod_cls, t, self.include_subclass) for t in self.module_type)
                    and (not self._path_regexes or any(r.match(f) for r in self._path_regexes))
                ),
                None,
            )
        if self._path_regexes:
            return first_or((f for f in stack.keys() if any(r.match(f) for r in self._path_regexes)), None)
        if self.any_of:
            for sub in self.any_of:
                if sub.matches_node(node):
                    fqn = sub.matched_module_fqn(node)
                    if fqn is not None:
                        return fqn
        return node.fqn or None

    def matches_node(self, node: IRFwOperation, *, stage_map: Optional[Dict[IRFwOperation, int]] = None) -> bool:
        """Check all per-node criteria (everything except graph-wide ``calls`` grouping)."""
        stack = node.module_stack or {}
        if self.module_type and not any(
            _match_module_type(mod_cls, t, self.include_subclass)
            for mod_cls in stack.values()
            for t in self.module_type
        ):
            return False
        if self._path_regexes and not any(r.match(f) for f in stack.keys() for r in self._path_regexes):
            return False
        if self._sig_regexes and not any(r.match(node.signature or '') for r in self._sig_regexes):
            return False
        if self.input_param and not all(spec.matches(node) for spec in self.input_param):
            return False
        if self._stage_set is not None:
            if stage_map is None or node not in stage_map:
                raise ValueError("Selector uses 'stages' but stage_map is not available yet")
            if stage_map[node] not in self._stage_set:
                return False
        if self.any_of and not any(sub.matches_node(node, stage_map=stage_map) for sub in self.any_of):
            return False
        if self.exclude and any(ex.matches_node(node, stage_map=stage_map) for ex in self.exclude):
            return False
        return True


def group_calls(
    nodes: Sequence[IRFwOperation],
    selector: NodeSelector,
    *,
    stage_map: Optional[Dict[IRFwOperation, int]] = None,
) -> List[List[IRFwOperation]]:
    """Group consecutive operators matching ``selector`` by module invocation."""
    groups: List[List[IRFwOperation]] = []
    current_key: Optional[Tuple[Optional[str], Optional[int]]] = None

    for node in nodes:
        if not selector.matches_node(node, stage_map=stage_map):
            current_key = None
            continue
        fqn = selector.matched_module_fqn(node)
        calls = node.module_call_stack or {}
        key = (fqn, calls.get(fqn) if fqn is not None else None)
        if key != current_key:
            groups.append([])
            current_key = key
        groups[-1].append(node)

    if selector.calls is not None:
        selected = _resolve_call_indices(selector.calls, len(groups))
        groups = [g for i, g in enumerate(groups) if i in selected]
    return groups


def select_nodes(
    nodes: Sequence[IRFwOperation],
    selector: NodeSelector,
    *,
    stage_map: Optional[Dict[IRFwOperation, int]] = None,
) -> List[IRFwOperation]:
    """Return all operators in ``nodes`` matching ``selector``, preserving graph order."""
    if selector.calls is None:
        return [n for n in nodes if selector.matches_node(n, stage_map=stage_map)]
    return [n for group in group_calls(nodes, selector, stage_map=stage_map) for n in group]
