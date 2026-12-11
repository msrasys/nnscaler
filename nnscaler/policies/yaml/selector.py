#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Operator selectors shared by every rule of a YAML policy."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.utils import first_or, load_type


# Three kinds of selectors, each a subset of the next:
# a module selector selects module calls, a region selector selects regions (module calls or region runs),
# and a selector selects operators.
MODULE_SELECTOR_KEYS = frozenset({'module_type', 'module_path', 'exclude'})
REGION_SELECTOR_KEYS = MODULE_SELECTOR_KEYS | {'region', 'runs', 'stages'}
SELECTOR_KEYS = REGION_SELECTOR_KEYS | {'signature', 'param'}
# kind -> (allowed keys, keys of which one is required)
_SELECTOR_KINDS = {
    'module selector': (MODULE_SELECTOR_KEYS, frozenset({'module_type', 'module_path'})),
    'region selector': (REGION_SELECTOR_KEYS, frozenset({'module_type', 'module_path', 'region'})),
}


def as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def compile_globs(patterns: Sequence[str], ctx: str) -> Optional[re.Pattern]:
    """One regex matching any of the fnmatch ``patterns`` (``*`` also crosses dots)."""
    if not patterns:
        return None
    if not all(isinstance(p, str) and p for p in patterns):
        raise ValueError(f"{ctx} must be a non-empty string or a list of them, got {patterns!r}")
    return re.compile('|'.join(f'(?:{fnmatch.translate(p)})' for p in patterns))


def resolve_indices(spec: Any, total: int, ctx: str) -> set:
    """Resolve ``int | 'start:stop[:step]' | list`` into indices of ``range(total)``, as Python indexes and slices.

    Out-of-range indices select nothing.
    """
    indices = range(total)
    result = set()
    for item in as_list(spec):
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError(f"{ctx} items must be ints or 'start:stop[:step]' strings, got {item!r}")
        try:
            if isinstance(item, str) and ':' in item:
                bounds = [b.strip() for b in item.split(':')]
                if len(bounds) > 3:
                    raise ValueError
                result.update(indices[slice(*(int(b) if b else None for b in bounds))])
            elif -total <= int(item) < total:
                result.add(indices[int(item)])
        except ValueError:
            raise ValueError(f"{ctx} has an invalid index or slice {item!r}") from None
    return result


def _resolve_class(target: Any, ctx: str) -> Any:
    """Import a dotted class name, so re-exported names (e.g. ``torch.nn.Embedding``) match by identity.

    A class in an op's module stack has been imported to build the model,
    so a name that cannot be imported can never match and is an error (usually a typo).
    Short names are kept and compared with ``cls.__name__``.
    """
    if isinstance(target, type):
        return target
    if not isinstance(target, str) or not target:
        raise ValueError(f"{ctx} must be class names, got {target!r}")
    if '.' not in target:
        return target
    try:
        loaded = load_type(target)
    except Exception as e:
        raise ValueError(f"{ctx}: cannot import class {target!r}") from e
    if not isinstance(loaded, type):
        raise ValueError(f"{ctx}: {target!r} is not a class")
    return loaded


def check_selector_kind(data: Any, kind: str, ctx: str) -> None:
    """Check that ``data`` and its ``exclude`` selectors are of ``kind`` ('module selector' or 'region selector').

    Module and region selectors take whole module calls or region runs,
    so what they select can be cut into pipeline stages or grouped for recompute without splitting a call.
    """
    keys, required = _SELECTOR_KINDS[kind]
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
    unknown = set(data) - keys
    if unknown:
        raise ValueError(f"{ctx} is a {kind} and only takes {sorted(keys)}, got {sorted(unknown)}")
    if not required & set(data):
        raise ValueError(f"{ctx} is a {kind} and requires one of {sorted(required)}")
    for sub in as_list(data.get('exclude')):
        check_selector_kind(sub, kind, f'{ctx}.exclude')


@dataclass(frozen=True)
class Selector:
    """Select forward operators; all given keys must hold (AND).

    Attributes:
        module_type: Classes of modules the op runs inside (any level of its module stack), like ``isinstance``:
            a module of a subclass matches too.
            A dotted name is imported and matched by identity (see ``_resolve_class``),
            and a short name matches ``cls.__name__`` of the class or any of its bases.
        module_path: Globs over module FQNs in the op's module stack.
        region: Globs over names of the ``nnscaler.region`` blocks the op runs inside (at any level).
        signature: Globs over the op signature.
        param: Globs over names of parameters the op consumes.
        runs: Indices of the runs to keep (see ``resolve_indices``):
            the calls of each module instance selected by ``module_type`` / ``module_path``, or the runs of each ``region``,
            counted per instance in forward order,
            e.g. the loop iteration of a layer that universal loops call repeatedly.
            Only runs with ops matched by the other keys count, and ``stages`` and ``exclude`` apply after.
        stages: Pipeline stage indices to keep (see ``resolve_indices``).
        exclude: Selectors whose matches are removed.
    """
    module_type: Tuple[Any, ...] = ()
    module_path: Optional[re.Pattern] = None
    region: Optional[re.Pattern] = None
    signature: Optional[re.Pattern] = None
    param: Optional[re.Pattern] = None
    runs: Any = None
    stages: Any = None
    exclude: Tuple['Selector', ...] = ()

    @classmethod
    def from_dict(cls, data: Dict[str, Any], ctx: str = 'selector') -> 'Selector':
        if not isinstance(data, dict):
            raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
        unknown = set(data) - SELECTOR_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")
        resolve_indices(data.get('runs'), 0, f'{ctx}.runs')
        resolve_indices(data.get('stages'), 0, f'{ctx}.stages')
        if 'runs' in data and not {'module_type', 'module_path', 'region'} & set(data):
            raise ValueError(f"{ctx}.runs counts the runs of the modules or regions given by module_type, module_path or region")
        return cls(
            module_type=tuple(_resolve_class(m, f'{ctx}.module_type') for m in as_list(data.get('module_type'))),
            module_path=compile_globs(as_list(data.get('module_path')), f'{ctx}.module_path'),
            region=compile_globs(as_list(data.get('region')), f'{ctx}.region'),
            signature=compile_globs(as_list(data.get('signature')), f'{ctx}.signature'),
            param=compile_globs(as_list(data.get('param')), f'{ctx}.param'),
            runs=data.get('runs'),
            stages=data.get('stages'),
            exclude=tuple(cls.from_dict(sub, f'{ctx}.exclude') for sub in as_list(data.get('exclude'))),
        )

    def _match_class(self, mod_cls: Any) -> bool:
        if not isinstance(mod_cls, type):
            return False
        # Like isinstance: a subclass matches through its MRO, also for short names.
        return any(
            c is target if isinstance(target, type) else c.__name__ == target
            for c in mod_cls.__mro__ for target in self.module_type
        )

    def module_fqn(self, node: IRFwOperation) -> Optional[str]:
        """Outermost module of ``node`` matching ``module_type`` and ``module_path``; None if they are not given."""
        if not self.module_type and self.module_path is None:
            return None
        return first_or(
            (fqn for fqn, mod_cls in (node.module_stack or {}).items()
             if (not self.module_type or self._match_class(mod_cls))
             and (self.module_path is None or self.module_path.match(fqn))),
        )

    def region_entry(self, node: IRFwOperation) -> Optional[Tuple[str, int]]:
        """Outermost ``(name, entry id)`` of the regions of ``node`` matching ``region``; None if not given."""
        if self.region is None:
            return None
        return first_or(entry for entry in (node.op_context or {}).get('regions', ()) if self.region.match(entry[0]))

    def call_key(self, node: IRFwOperation) -> Tuple[Any, Optional[int]]:
        """Identify the call ``node`` belongs to, as ``(instance, invocation id)``.

        With ``region``, a call is one run of the matched region, of the module given by the module keys if any.
        Otherwise it is one call of the matched module.
        """
        entry = self.region_entry(node)
        if entry is not None:
            return (self.module_fqn(node), entry[0]), entry[1]
        fqn = self.module_fqn(node)
        return fqn, (node.module_call_stack or {}).get(fqn)

    def _match_node(self, node: IRFwOperation) -> bool:
        if (self.module_type or self.module_path is not None) and self.module_fqn(node) is None:
            return False
        if self.region is not None and self.region_entry(node) is None:
            return False
        if self.signature is not None and not self.signature.match(node.signature or ''):
            return False
        if self.param is not None and not any(
            isinstance(t, IRSubTensor) and t.is_param() and self.param.match(t.name or '')
            for t in node.inputs()
        ):
            return False
        return True

    def select(
        self, nodes: Sequence[IRFwOperation], stage_of: Optional[Dict[IRFwOperation, int]] = None,
    ) -> List[IRFwOperation]:
        """Matched operators of ``nodes`` in graph order."""
        matched = [n for n in nodes if self._match_node(n)]
        if self.runs is not None:
            # Number the calls of each module instance (its FQN) separately.
            instance_calls: Dict[Optional[str], List[List[IRFwOperation]]] = {}
            for call in group_calls(nodes, self, set(matched)):
                instance_calls.setdefault(self.call_key(call[0])[0], []).append(call)
            kept = {
                n for calls in instance_calls.values()
                for i in resolve_indices(self.runs, len(calls), 'runs') for n in calls[i]
            }
            matched = [n for n in matched if n in kept]
        if self.stages is not None:
            if stage_of is None:
                raise ValueError("'stages' cannot be used before pipeline stages are assigned")
            nstages = max(stage_of.values(), default=0) + 1
            keep = resolve_indices(self.stages, nstages, 'stages')
            # An out-of-range stage is a mistake, unlike a slice, which may cover fewer stages than it names.
            if any(
                not (isinstance(s, str) and ':' in s) and not -nstages <= int(s) < nstages
                for s in as_list(self.stages)
            ):
                raise ValueError(f"stages {self.stages!r} is out of range for {nstages} pipeline stages")
            matched = [n for n in matched if stage_of[n] in keep]
        for sub in self.exclude:
            excluded = set(sub.select(nodes, stage_of))
            matched = [n for n in matched if n not in excluded]
        return matched


def group_calls(nodes: Sequence[IRFwOperation], selector: Selector, members: set) -> List[List[IRFwOperation]]:
    """Split the ``members`` of ``nodes`` into module calls in graph order.

    A key with an invocation id identifies its call,
    even when ops of other calls (e.g. of a submodule) come in between.
    A key without an invocation id cannot tell repeated calls of a module apart,
    so its call ends at the next member with another key or at a non-member op.
    """
    # Calls in order of their first op, keyed by call key, or by a fresh object for a run without id.
    calls: Dict[Any, List[IRFwOperation]] = {}
    run, prev, gap = None, None, False
    for node in nodes:
        if node not in members:
            gap = True
            continue
        key = selector.call_key(node)
        if key[1] is not None:
            calls.setdefault(key, []).append(node)
        else:
            if run is None or key != prev or gap:
                run = object()
                calls[run] = []
            calls[run].append(node)
        prev, gap = key, False
    return list(calls.values())
