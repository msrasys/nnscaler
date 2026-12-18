#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Operator selectors shared by every rule of a YAML policy."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import re
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Sequence, Set, Tuple, TypeVar, Union

from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRSubTensor
from nnscaler.utils import first_or, load_type


_T = TypeVar('_T')
ClassTarget = Union[type, str]
IndexSpec = Union[None, int, str, Sequence[Union[int, str]]]


class CallKey(NamedTuple):
    """Identity of one module call or ``nnscaler.region`` run."""
    fqn: Optional[str]      # matched module FQN, or None
    region: Optional[str]   # matched region name, or None
    call_id: Optional[int]  # invocation id (region entry id or module call id)

    @property
    def instance(self) -> Tuple[Optional[str], Optional[str]]:
        """Identify the module/region instance across repeated runs."""
        return (self.fqn, self.region)


# Three kinds of selectors, each a subset of the next:
# a module selector selects module calls, a region selector selects regions (module calls or region runs),
# and a selector selects operators.
MODULE_TARGET_KEYS = frozenset({'module_type', 'module_path'})
REGION_TARGET_KEYS = MODULE_TARGET_KEYS | {'region'}
MODULE_SELECTOR_KEYS = MODULE_TARGET_KEYS | {'exclude'}
REGION_SELECTOR_KEYS = MODULE_SELECTOR_KEYS | {'region', 'runs', 'stages'}
SELECTOR_KEYS = REGION_SELECTOR_KEYS | {'signature', 'param', 'comment'}
# kind -> (allowed keys, keys of which one is required)
_SELECTOR_KINDS = {
    'module': (MODULE_SELECTOR_KEYS, MODULE_TARGET_KEYS),
    'region': (REGION_SELECTOR_KEYS, REGION_TARGET_KEYS),
}


def as_list(value: Union[None, _T, List[_T], Tuple[_T, ...]]) -> List[_T]:
    """Normalize a YAML scalar-or-list field into a list (``None`` becomes ``[]``)."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _compile_globs(patterns: Sequence[str], ctx: str) -> Optional[re.Pattern]:
    """One regex matching any of the fnmatch ``patterns`` (``*`` also crosses dots)."""
    if not patterns:
        return None
    if not all(isinstance(p, str) and p for p in patterns):
        raise ValueError(f"{ctx} must be a non-empty string or a list of them, got {patterns!r}")
    return re.compile('|'.join(f'(?:{fnmatch.translate(p)})' for p in patterns))


def _resolve_indices(
    spec: IndexSpec, total: int, ctx: str, *, allow_out_of_range: bool = True,
) -> Set[int]:
    """Resolve an index/slice selector into a set of 0-based indices in ``range(total)``.

    Args:
        spec: ``None``, an ``int``, a ``'start:stop[:step]'`` slice string, a numeric string (e.g. ``'-1'``),
            or a list/tuple combining any of those (union semantics).
        total: Total number of items (e.g. runs of an instance or pipeline stages).
            Pass ``0`` to validate syntax eagerly before ``total`` is known.
        ctx: Field name prefix used in error messages.
        allow_out_of_range: When ``True`` (default), out-of-range integer indices are silently ignored;
            when ``False``, an out-of-range integer index raises ``ValueError``.
            Slices follow Python slicing semantics and never raise on out-of-range bounds,
            so a range like ``'0:4'`` can be reused across models with fewer stages.

    Returns:
        Set of normalized non-negative indices in ``[0, total)``.
        Negative indices count from the end.

    Examples:
        - ``_resolve_indices(-1, 4, 'runs')`` -> ``{3}``
        - ``_resolve_indices('0:2', 4, 'stages')`` -> ``{0, 1}``
        - ``_resolve_indices(['0:2', -1], 5, 'runs')`` -> ``{0, 1, 4}``
    """
    indices = range(total)
    result = set()
    for item in as_list(spec):
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError(f"{ctx} items must be ints or 'start:stop[:step]' strings, got {item!r}")
        if isinstance(item, str) and ':' in item:
            try:
                bounds = [b.strip() for b in item.split(':')]
                if len(bounds) > 3:
                    raise ValueError
                result.update(indices[slice(*(int(b) if b else None for b in bounds))])
            except ValueError:
                raise ValueError(f"{ctx} has an invalid index or slice {item!r}") from None
        else:
            try:
                idx = int(item)
            except ValueError:
                raise ValueError(f"{ctx} has an invalid index or slice {item!r}") from None
            if -total <= idx < total:
                result.add(indices[idx])
            elif not allow_out_of_range:
                raise ValueError(f"{ctx} {spec!r} is out of range for {total} {ctx}")
    return result


def _resolve_class(target: ClassTarget, ctx: str) -> ClassTarget:
    """Normalize one ``module_type`` entry into a class object or short class name.

    A dotted name (e.g. ``torch.nn.Embedding``) is imported eagerly so re-exported classes
    match by identity; failing to import raises ``ValueError`` (usually a typo, since any class
    in an op's module stack was already imported to build the model).
    A short name without dots is returned as-is and matched against ``cls.__name__`` in MRO.

    Args:
        target: A ``type`` object, a dotted class path string, or a short class name string.
        ctx: Field name prefix used in error messages.

    Returns:
        A ``type`` object (for type inputs or dotted paths) or a non-empty short class name ``str``.

    Examples:
        - ``_resolve_class('torch.nn.Embedding', 'module_type')`` -> ``torch.nn.modules.sparse.Embedding``
        - ``_resolve_class('Block', 'module_type')`` -> ``'Block'``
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


def check_selector_kind(
    data: Dict[str, Any], kind: Literal['module', 'region'], ctx: str,
) -> None:
    """
    Check that ``data`` and its ``exclude`` selectors are of ``kind`` ('module' or 'region').
    """
    keys, required = _SELECTOR_KINDS[kind]
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
    unknown = set(data) - keys
    if unknown:
        raise ValueError(f"{ctx} is a {kind} selector and only takes {sorted(keys)}, got {sorted(unknown)}")
    if not any(as_list(data.get(k)) for k in required):
        raise ValueError(f"{ctx} is a {kind} selector and requires a non-empty {sorted(required)}")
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
        comment: Globs over the op comment (typically its source location and code line).
        runs: Indices of the runs to keep (see ``_resolve_indices``):
            the calls of each module instance selected by ``module_type`` / ``module_path``, or the runs of each ``region``,
            counted per instance in forward order,
            e.g. the loop iteration of a layer that universal loops call repeatedly.
            Only runs with ops matched by the other keys count, and ``stages`` and ``exclude`` apply after.
        stages: Pipeline stage indices to keep (see ``_resolve_indices``).
        exclude: Selectors whose matches are removed.
    """
    module_type: Tuple[ClassTarget, ...] = ()
    module_path: Optional[re.Pattern] = None
    region: Optional[re.Pattern] = None
    signature: Optional[re.Pattern] = None
    param: Optional[re.Pattern] = None
    comment: Optional[re.Pattern] = None
    runs: IndexSpec = None
    stages: IndexSpec = None
    exclude: Tuple['Selector', ...] = ()

    @classmethod
    def from_dict(cls, data: Dict[str, Any], ctx: str = 'selector') -> 'Selector':
        """Parse and validate a selector mapping from YAML.

        Validates key names and ``runs``/``stages`` syntax eagerly (before a graph is available),
        imports dotted class names in ``module_type``, and compiles glob patterns into regexes.
        """
        if not isinstance(data, dict):
            raise ValueError(f"{ctx} must be a mapping, got {type(data).__name__}")
        unknown = set(data) - SELECTOR_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in {ctx}: {sorted(unknown)}")
        _resolve_indices(data.get('runs'), 0, f'{ctx}.runs')
        _resolve_indices(data.get('stages'), 0, f'{ctx}.stages')
        if data.get('runs') is not None and not any(as_list(data.get(k)) for k in REGION_TARGET_KEYS):
            raise ValueError(f"{ctx}.runs counts the runs of the modules or regions given by module_type, module_path or region")
        return cls(
            module_type=tuple(_resolve_class(m, f'{ctx}.module_type') for m in as_list(data.get('module_type'))),
            module_path=_compile_globs(as_list(data.get('module_path')), f'{ctx}.module_path'),
            region=_compile_globs(as_list(data.get('region')), f'{ctx}.region'),
            signature=_compile_globs(as_list(data.get('signature')), f'{ctx}.signature'),
            param=_compile_globs(as_list(data.get('param')), f'{ctx}.param'),
            comment=_compile_globs(as_list(data.get('comment')), f'{ctx}.comment'),
            runs=data.get('runs'),
            stages=data.get('stages'),
            exclude=tuple(cls.from_dict(sub, f'{ctx}.exclude') for sub in as_list(data.get('exclude'))),
        )

    def _match_class(self, mod_cls: type) -> bool:
        """Check whether ``mod_cls`` (or any base in its MRO) matches any entry in ``module_type``."""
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

    def call_key(self, node: IRFwOperation) -> CallKey:
        """Identify the call ``node`` belongs to as a ``CallKey(fqn, region, call_id)``.

        With ``region``, a call is one run of the matched region (scoped by the matched module if any).
        Otherwise it is one call of the matched module.
        """
        fqn = self.module_fqn(node)
        entry = self.region_entry(node)
        if entry is not None:
            return CallKey(fqn=fqn, region=entry[0], call_id=entry[1])
        return CallKey(fqn=fqn, region=None, call_id=(node.module_call_stack or {}).get(fqn))

    def _match_node(self, node: IRFwOperation) -> bool:
        """Evaluate per-operator criteria (``module_type``, ``module_path``, ``region``, ``signature``, ``param``, ``comment``).

        Graph-wide filters (``runs``, ``stages``, ``exclude``) are applied later in ``select``.
        """
        if (self.module_type or self.module_path is not None) and self.module_fqn(node) is None:
            return False
        if self.region is not None and self.region_entry(node) is None:
            return False
        if self.signature is not None and not self.signature.match(node.signature or ''):
            return False
        if self.param is not None and not any(
            isinstance(t, IRSubTensor) and t.is_param() and self.param.match(t.name or '')
            for t in node.iobjs()
        ):
            return False
        if self.comment is not None and (not node.comment or not self.comment.match(node.comment)):
            return False
        return True

    def select(
        self, nodes: Sequence[IRFwOperation], stage_of: Optional[Dict[IRFwOperation, int]] = None,
    ) -> List[IRFwOperation]:
        """Return operators of ``nodes`` matched by this selector, in graph order.

        Filters run in four stages:
        1. per-operator criteria (``_match_node``);
        2. ``runs``: group matched ops per module/region instance via ``group_calls`` and keep selected run indices;
        3. ``stages``: keep ops whose assigned pipeline stage is in the resolved stage set;
        4. ``exclude``: evaluate each excluded selector over the full ``nodes`` and subtract its matches.
        """
        matched = [n for n in nodes if self._match_node(n)]
        if self.runs is not None:
            # Number the calls of each module/region instance separately.
            instance_calls: Dict[Tuple[Optional[str], Optional[str]], List[List[IRFwOperation]]] = {}
            for call in self._group_calls(nodes, set(matched)):
                instance_calls.setdefault(self.call_key(call[0]).instance, []).append(call)
            kept: Set[IRFwOperation] = set()
            for calls in instance_calls.values():
                for i in _resolve_indices(self.runs, len(calls), 'runs'):
                    kept.update(calls[i])
            matched = [n for n in matched if n in kept]
        if self.stages is not None:
            if stage_of is None:
                raise ValueError("'stages' cannot be used before pipeline stages are assigned")
            nstages = max(stage_of.values(), default=0) + 1
            keep = _resolve_indices(self.stages, nstages, 'stages', allow_out_of_range=False)
            matched = [n for n in matched if stage_of[n] in keep]
        for sub in self.exclude:
            # Evaluate on full `nodes` (not `matched`) so `sub.runs` counts all runs in the graph
            # and non-matched gaps stay intact when grouping calls without call ids.
            excluded = set(sub.select(nodes, stage_of))
            matched = [n for n in matched if n not in excluded]
        return matched

    def group_calls(self, nodes: Sequence[IRFwOperation]) -> List[List[IRFwOperation]]:
        """Select operators from ``nodes`` and group them into module calls or region runs in graph order."""
        return self._group_calls(nodes, set(self.select(nodes)))

    def _group_calls(
        self, nodes: Sequence[IRFwOperation], members: Set[IRFwOperation],
    ) -> List[List[IRFwOperation]]:
        """Split ``members`` of ``nodes`` into module calls or region runs in graph order.

        A key with an invocation id identifies its call,
        even when ops of other calls (e.g. of a submodule) come in between.
        A key without an invocation id cannot tell repeated calls of a module apart,
        so its call ends at the next member with another key or at a non-member op.
        """
        # Calls in order of their first op, keyed by call key, or by a fresh object for a run without id.
        calls: Dict[Union[CallKey, object], List[IRFwOperation]] = {}
        run, prev, gap = None, None, False
        for node in nodes:
            if node not in members:
                gap = True
                continue
            key = self.call_key(node)
            if key.call_id is not None:
                calls.setdefault(key, []).append(node)
            else:
                if run is None or key != prev or gap:
                    run = object()
                    calls[run] = []
                calls[run].append(node)
            prev, gap = key, False
        return list(calls.values())
