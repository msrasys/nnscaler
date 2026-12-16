# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Opt-in, dependency-checked scheduling of independent module branches.

Rules select *pure* module invocations by qualified-name glob. No model-specific
operators are recognized here. Scheduling is local to a materialized segment;
pipeline stages, collectives and checkpoint boundaries retain their order.
"""

from collections import defaultdict
from dataclasses import InitVar, dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Optional, Union

import torch

from nnscaler.graph.tracer.torch_fx_patcher import side_effectful_inplace_ops, torch_random_functions
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.cten import IRObject, IRTensor
from nnscaler.ir.adapter import IRAdapter
from nnscaler.ir.adapter.prim import (
    IdentityPrim,
    SelectPrim,
    MergeDimPrim,
    SumPrim,
    ChunkPrim,
    VChunkPrim,
    SplitAllGatherPrim,
)


_DROPOUT_NAMES = {
    'dropout', 'dropout1d', 'dropout2d', 'dropout3d', 'feature_dropout', 'alpha_dropout', 'feature_alpha_dropout',
}
_RANDOM_OP_NAMES = {op.__name__ for op in torch_random_functions} | {'rrelu', 'gumbel_softmax'}
_INPLACE_OPERATOR_NAMES = {f'{op.__module__}.{op.__name__}' for op in side_effectful_inplace_ops}


@dataclass(frozen=True)
class ModuleStreamRule:
    module: str
    stream: str = 'module_overlap'
    launch_before: Optional[str] = None
    split_before: Optional[str] = None
    resume_before: Optional[str] = None
    launch_after: Optional[str] = None
    resume_after: Optional[str] = None
    recompute_only: bool = False
    overlap_backward: bool = False
    recompute_prefetch_on: Optional[str] = None
    recompute_prefetch_phase: str = 'forward'
    recompute_prefetch_bytes: int = 1024 ** 3
    backward_on: Optional[str] = None
    operators: Optional[Union[str, tuple[str, ...]]] = None
    weight_backward_only: bool = False
    accumulate_weight_grads: InitVar[bool] = False  # Constructor compatibility for earlier dW rules.
    recompute_saved_state: bool = False
    _codegen_version: int = field(default_factory=lambda: 49, init=False, repr=False)

    def __post_init__(self, accumulate_weight_grads):
        for name in ('module', 'stream'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f'{name} must be a nonempty string')
        self._validate_async_schedule()
        if self.stream == 'default' and not (
            self.recompute_prefetch_on or (self.recompute_only and self.recompute_saved_state)
            or (self.weight_backward_only and self.backward_on)
            or (self.launch_after and not self.resume_before)
        ):
            raise ValueError('The caller stream requires an asynchronous after-launch window, anchored dW, or checkpoint replay')
        for name in (
            'launch_before',
            'launch_after',
            'split_before',
            'resume_before',
            'resume_after',
            'recompute_prefetch_on',
            'backward_on',
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f'{name} must be a nonempty string or None')
        for name in ('recompute_only', 'overlap_backward', 'weight_backward_only', 'recompute_saved_state'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be a boolean')
        if (self.launch_before and self.launch_after) or (self.resume_before and self.resume_after):
            raise ValueError('Use either before or after for each launch anchor')
        if (self.split_before is None) != (self.resume_before is None and self.resume_after is None):
            raise ValueError('split_before and a resume anchor must be specified together')
        if self.operators is not None:
            patterns = (self.operators,) if isinstance(self.operators, str) else self.operators
            if (
                not isinstance(patterns, (tuple, list))
                or not patterns
                or any(not isinstance(p, str) or not p for p in patterns)
            ):
                raise ValueError('operators requires nonempty operator signature patterns')
            object.__setattr__(self, 'operators', tuple(patterns))
            if self.recompute_only or self.split_before:
                raise ValueError('Operator selection cannot split modules or select recompute regions')
        if self.recompute_saved_state and (not self.recompute_only or
                (self.recompute_prefetch_on and not (self.stream == 'default' and self.recompute_prefetch_phase == 'backward'))):
            raise ValueError('Saved-state replay supports ordinary recomputation or backward prefetch on the caller')
        if self.recompute_prefetch_on is not None:
            if not self.recompute_only:
                raise ValueError('Checkpoint prefetch requires recompute_only')
        elif self.recompute_prefetch_phase != 'forward' or self.recompute_prefetch_bytes != 1024 ** 3:
            raise ValueError('Prefetch phase/budget require recompute_prefetch_on')
        if self.recompute_prefetch_phase not in ('forward', 'backward'):
            raise ValueError('Prefetch phase must be forward or backward')
        if type(self.recompute_prefetch_bytes) is not int or self.recompute_prefetch_bytes <= 0:
            raise ValueError('Checkpoint prefetch budget must be a positive integer')
        if type(accumulate_weight_grads) is not bool:
            raise ValueError('accumulate_weight_grads must be a boolean')
        if accumulate_weight_grads and not self.weight_backward_only:
            raise ValueError('accumulate_weight_grads requires weight_backward_only')
        if self.weight_backward_only and (
            not self.operators or self.recompute_only or self.overlap_backward
            or self.launch_before or self.launch_after or self.split_before
            or self.resume_before or self.resume_after
        ):
            raise ValueError('Weight-backward rules require cooperative operators without forward placement')
        if self.recompute_only and (
            self.launch_before
            or self.launch_after
            or self.split_before
            or self.resume_before
            or self.resume_after
            or self.overlap_backward
            or self.backward_on
        ):
            raise ValueError('Recompute-only rules cannot also move forward computation')
        if self.overlap_backward and not (self.launch_before or self.launch_after):
            raise ValueError('Backward overlap requires a launch anchor')
        if self.backward_on is not None and not (self.overlap_backward or self.weight_backward_only):
            raise ValueError('backward_on requires backward overlap or weight-backward scheduling')

    def _validate_async_schedule(self):
        if self.stream != 'default' and (self.overlap_backward or self.recompute_prefetch_on
                                         or (self.weight_backward_only and self.backward_on)):
            raise ValueError("Async backward and checkpoint prefetch windows now run on the caller. "
                             "Set stream='default' and use launch_after for a forward branch, then regenerate.")


def normalize_multi_stream_ops(patterns):
    if not isinstance(patterns, (list, tuple)) or any(not isinstance(p, str) or not p for p in patterns):
        raise ValueError('multi_stream_ops must be a list of nonempty operator signature patterns')
    return tuple(patterns)


def normalize_module_stream_rules(rules):
    if not isinstance(rules, (list, tuple)):
        raise ValueError('module_streams must be a list of module stream rules')

    def normalize(rule):
        values = vars(rule) if isinstance(rule, ModuleStreamRule) else dict(rule)
        if values.get('cuda_graph', False) is not False:
            raise ValueError("Module CUDA graph staging was retired. Remove cuda_graph and regenerate the module.")
        if values.get('recompute_ready_on') is not None:
            raise ValueError("recompute_ready_on was retired. Set stream='default', recompute_prefetch_on to "
                             "the backward anchor, and recompute_prefetch_phase='backward', then regenerate.")
        if isinstance(rule, ModuleStreamRule):
            rule._validate_async_schedule()
            return rule
        values.pop('cuda_graph', None)
        values.pop('recompute_ready_on', None)
        values.pop('_codegen_version', None)  # asdict/YAML round trips use the current compiler
        return ModuleStreamRule(**values)

    return tuple(normalize(rule) for rule in rules)


@dataclass
class ModuleStreamRegion:
    key: str
    stream: str
    nodes: list
    inputs: tuple
    outputs: tuple
    ready_before: object = None
    caller_outputs: tuple = ()
    overlap_backward: bool = False
    backward_anchor: object = None
    rule: Optional[ModuleStreamRule] = None


def _op_name(signature):
    # Explicit ATen calls may end in an overload name, e.g. aten.dropout.default.
    if signature.startswith('torch.ops.aten.'):
        return signature.split('.', 4)[3]
    return signature.rsplit('.', 1)[-1]


@lru_cache(None)
def _has_seeded_overload(name):
    packet = getattr(torch.ops.aten, name, None)
    return hasattr(packet, 'overloads') and any(
        torch.Tag.nondeterministic_seeded in getattr(packet, overload).tags for overload in packet.overloads()
    )


def _argument(node, key, index, default=None):
    return node.kwargs.get(key, node.input(index) if len(node.inputs()) > index else default)


def _zero_probability(value):
    return type(value) in (int, float, bool) and value == 0


def _unsafe(node):
    if not isinstance(node, IRFwOperation):
        return True
    if _may_write(node):
        return True
    namespace = node.signature.rpartition('.')[0]
    if (namespace not in ('torch', 'torch.Tensor', 'torch.nn.functional', 'torch._C._nn', 'torch._C._VariableFunctions')
            and not node.signature.startswith('torch.ops.aten.')):
        return node.signature in ('nnscaler.runtime.function.rand', 'nnscaler.runtime.function.randn',
                                  'nnscaler.runtime.function.nndropout')
    name = _op_name(node.signature)
    if name in _DROPOUT_NAMES:
        # Functional wrappers use 'training'; torch/ATen use 'train'.
        default_training = node.signature not in (
            'torch.nn.functional.alpha_dropout', 'torch.nn.functional.feature_alpha_dropout',
        )
        training = _argument(node, 'training', 2, default_training)
        return node.kwargs.get('train', training) is not False and not _zero_probability(_argument(node, 'p', 1))
    if name == 'scaled_dot_product_attention':
        # SDPA draws dropout masks even in eval mode. Only a known zero is pure.
        return not _zero_probability(_argument(node, 'dropout_p', 4, 0.0))
    if node.signature == 'torch.nn.functional.multi_head_attention_forward':
        return _argument(node, 'training', 13, True) is not False and not _zero_probability(
            _argument(node, 'dropout_p', 10)
        )
    if (node.signature.startswith('torch.nn.functional.')
            and name.lstrip('_').startswith(('fractional_max_pool2d', 'fractional_max_pool3d'))):
        # The functional wrapper generates samples unless an actual tensor is supplied.
        return not isinstance(_argument(node, '_random_samples', 5), (IRTensor, torch.Tensor))
    return name in _RANDOM_OP_NAMES or _has_seeded_overload(name)


def _may_write(node):
    name = _op_name(node.signature)
    inplace = node.kwargs.get('inplace', False)
    if node.signature.startswith('torch.nn.functional.') and name in _DROPOUT_NAMES:
        inplace = _argument(node, 'inplace', 3, False)
    return (inplace or node.kwargs.get('out') is not None
            or node.signature in _INPLACE_OPERATOR_NAMES or (name.endswith('_') and not name.startswith('__'))
            or name in ('__setitem__', 'setitem', 'batch_norm'))


def _local_adapter(node):
    # A SplitAllGather executes only a local slice in forward. Its backward
    # collective follows autograd's stream semantics, like any original op.
    return isinstance(node, IRAdapter) and all(
        type(prim)
        in (
            IdentityPrim,
            SelectPrim,
            MergeDimPrim,
            SumPrim,
            ChunkPrim,
            VChunkPrim,
            SplitAllGatherPrim,
        )
        for prim in node.prims
    )


def _local_container_read(node):
    """A constant-key projection from traced builtin metadata, without kernels.

    Only exclusively used reads join an operator branch. The usual mutation
    barriers still apply; custom containers/keys and tensor indexing are not
    inferred as movable dependencies.
    """
    if node.signature != '_operator.getitem' or len(node.inputs()) != 2:
        return False
    container, key = node.inputs()
    if not isinstance(container, IRObject) or isinstance(container, IRTensor):
        return False
    value = container.value
    return (type(value) is dict and type(key) in (str, int)) or (type(value) in (list, tuple) and type(key) is int)


def matching_module(node, pattern):
    """Innermost matching module in this traced invocation."""
    return next((path for path in reversed(node.module_stack or {}) if fnmatchcase(path, pattern)), None)


def resolve_anchor(nodes, site, path, pattern, excluded, *, include_selected, action):
    """Find a unique anchor in the nearest enclosing invocation where it exists."""
    stack = list(site.module_stack)
    parents = list(reversed(stack[:stack.index(path) + int(include_selected)]))
    if not parents or parents[-1] != '':
        parents.append('')
    for parent in parents:
        call = (site.module_call_stack or {}).get(parent)
        candidates = [node for node in nodes if node not in excluded and fnmatchcase(node.signature, pattern)
                      and (not parent or parent in (node.module_stack or {}))
                      and (call is None or (node.module_call_stack or {}).get(parent) == call)]
        if candidates:
            break
    if len(candidates) != 1:
        raise ValueError(f'{path}: expected one {action} anchor {pattern!r}, found {len(candidates)}')
    return candidates[0]


def plan_module_streams(nodes, outputs, rules):
    """Return reordered nodes, side regions and consumer joins; never mutate IR.

    A launch anchor is an operator signature glob in the selected module's
    enclosing invocation, or in the selected invocation itself when filtering
    by ``operators``. ``split_before`` is a relative child-module glob.
    Known mutations/random operators and invalid data dependencies fail closed.
    The caller explicitly opts in to reordering pure custom operators.
    """
    nodes = list(nodes)
    if not rules:
        return nodes, {}, {}
    positions = {node: i for i, node in enumerate(nodes)}
    producers = {obj: node for node in nodes for obj in node.oobjs()}
    consumers = defaultdict(list)
    for node in nodes:
        for obj in node.iobjs():
            consumers[obj].append(node)
    graph_outputs = set(outputs)
    regions, placements, selected = {}, defaultdict(list), set()

    for rule in normalize_module_stream_rules(rules):
        if rule.recompute_only or rule.weight_backward_only:
            continue
        invocations = defaultdict(list)
        for node in nodes:
            if rule.operators is not None and not any(
                fnmatchcase(node.signature, pattern) for pattern in rule.operators
            ):
                continue
            path = matching_module(node, rule.module)
            if path is not None:
                key = (path, (node.module_call_stack or {}).get(path))
                invocations[key].append(node)

        for invocation, branch in invocations.items():
            path, _ = invocation
            site = branch[0]
            original_branch = set(branch)
            if any(n in selected for n in branch):
                raise ValueError(f'Overlapping module stream rules for {path}')
            unsafe = next((n for n in branch if _unsafe(n)), None)
            if unsafe is not None:
                raise ValueError(f'Module stream rule for {path} includes a mutation or unsupported operation: '
                                 f'{unsafe.signature}')
            # Materialization inserts local layout adapters with no module
            # stack. Include those used exclusively by this branch; otherwise
            # a reshape can move while its slice remains at the old location.
            branch_set = set(branch)
            changed = True
            while changed:
                changed = False
                for node in nodes:
                    if node in branch_set or node in selected:
                        continue
                    if not (
                        _local_adapter(node)
                        or node.name == 'multiref'
                        or (rule.operators is not None and _local_container_read(node))
                    ):
                        continue
                    users = {c for obj in node.oobjs() for c in consumers[obj]}
                    if users and users <= branch_set and not any(obj in graph_outputs for obj in node.oobjs()):
                        branch_set.add(node)
                        changed = True
            branch = sorted(branch_set, key=positions.__getitem__)
            chunks = [branch]
            if rule.split_before is not None:
                split = next(
                    (
                        i
                        for i, n in enumerate(branch)
                        if any(
                            fnmatchcase(p[len(path) + 1 :], rule.split_before)
                            for p in (n.module_stack or {})
                            if p.startswith(path + '.')
                        )
                    ),
                    None,
                )
                if split is None or split == 0:
                    raise ValueError(f'No nonempty split at {rule.split_before!r} in {path}')
                chunks = [branch[:split], branch[split:]]

            backward_override = None
            if rule.backward_on is not None:
                backward_override = resolve_anchor(nodes, site, path, rule.backward_on, branch_set,
                                                   include_selected=rule.operators is not None, action='backward')
                if backward_override.recompute is not None:
                    raise ValueError(f'{path}: backward anchor must remain outside checkpoints')
            anchors = (
                (rule.launch_before or rule.launch_after, bool(rule.launch_after)),
                (rule.resume_before or rule.resume_after, bool(rule.resume_after)),
            )
            for chunk, (anchor, after) in zip(chunks, anchors):
                destination = positions[chunk[0]]
                ready_before = None
                backward_anchor = backward_override
                if anchor:
                    target = resolve_anchor(nodes, site, path, anchor, branch_set,
                                            include_selected=rule.operators is not None, action='launch')
                    destination = positions[target] + int(after)
                    ready_before = target if after else None
                    if backward_override is None:
                        backward_anchor = target if rule.overlap_backward else None
                # Already-available synthesized inputs need not move with the
                # module. Preserve their original position and other users.
                chunk = [n for n in chunk if n in original_branch or positions[n] >= destination]
                if destination > positions[chunk[0]]:
                    raise ValueError(f'{path}: module stream launch must not move computation later')
                # Noncontiguous operator selections move each node to this boundary.
                # A later member can cross a write even when the first one does not.
                # After-launch captures readiness before the anchor. Its writes
                # can race the branch just like a write in the crossed interval.
                begin, end = destination - int(after), positions[chunk[-1]]
                barriers = [
                    n
                    for n in nodes[begin:end]
                    if n not in branch_set
                    if not isinstance(n, IRAdapter) and n.signature.rsplit('.', 1)[-1] != 'multiref' and _unsafe(n)
                ]
                if barriers:
                    raise ValueError(
                        f'{path}: cannot move a module across a mutation or unsupported operation: '
                        f'{[(type(n).__name__, n.signature) for n in barriers]}'
                    )
                # Main-stream adapters retain their original ordering. Moving
                # an independent pure branch past them is safe; dependencies on
                # their outputs are checked below. Adapters in the moved branch
                # itself remain unsupported.
                chunk_set = set(chunk)
                gids = {n.recompute for n in chunk if n.recompute is not None}
                if any(n.recompute in gids and n not in chunk_set for n in nodes):
                    raise ValueError(f'{path}: module stream split crosses a recompute region')
                if (
                    0 < destination < len(nodes)
                    and nodes[destination].recompute is not None
                    and nodes[destination].recompute == nodes[destination - 1].recompute
                ):
                    raise ValueError(f'{path}: launch anchor is inside a recompute region')
                if ready_before is not None and ready_before.recompute is not None:
                    raise ValueError(f'{path}: after-launch anchor cannot be inside a recompute region')
                inputs = tuple(
                    dict.fromkeys(obj for n in chunk for obj in n.iobjs() if producers.get(obj) not in chunk_set)
                )
                region_outputs = tuple(
                    dict.fromkeys(
                        obj
                        for n in chunk
                        for obj in n.oobjs()
                        if obj in graph_outputs or any(c not in chunk_set for c in consumers[obj])
                    )
                )
                key = f'module_stream_{len(regions)}'
                region = ModuleStreamRegion(
                    key,
                    rule.stream,
                    chunk,
                    inputs,
                    region_outputs,
                    ready_before,
                    overlap_backward=rule.overlap_backward and any(
                        isinstance(obj, IRTensor) and obj.requires_grad for obj in region_outputs),
                    backward_anchor=backward_anchor, rule=rule,
                )
                regions[key] = region
                placements[destination].append(region)
                selected.update(chunk)

    ordered = []
    for i, node in enumerate(nodes):
        for region in placements[i]:
            ordered.extend(region.nodes)
        if node not in selected:
            ordered.append(node)
    # An explicit launch point may be the segment's final operation. Keep
    # regions delayed to that boundary in the plan and its tensor lifetimes.
    for region in placements[len(nodes)]:
        ordered.extend(region.nodes)
    new_positions = {node: i for i, node in enumerate(ordered)}
    for node in ordered:
        for obj in node.iobjs():
            producer = producers.get(obj)
            if producer is not None and producer != node and new_positions[producer] >= new_positions[node]:
                raise ValueError(
                    f'Module stream launch violates dependency {producer.signature} -> {node.signature}: {producer}'
                )

    # A stream join is needed at the first consumer outside each region. Later
    # consumers are ordered by the caller stream; same-stream regions need none.
    owners = {n: r for r in regions.values() for n in r.nodes}
    for region in regions.values():
        if region.overlap_backward and region.backward_anchor in owners:
            raise ValueError('Backward anchors must remain on the caller stream')
        if region.overlap_backward:
            if (region.ready_before is not region.backward_anchor
                    and any(new_positions[n] >= new_positions[region.backward_anchor] for n in region.nodes)):
                raise ValueError('Explicit backward anchor must follow all selected forward chunks')
        region.caller_outputs = tuple(
            obj for obj in region.outputs if obj in graph_outputs or any(node not in owners for node in consumers[obj])
        )
    for region in regions.values():
        if region.ready_before is None:
            continue
        if region.ready_before in owners:
            raise ValueError('After-launch anchors must remain on the caller stream')
        for obj in region.inputs:
            producer = producers.get(obj)
            if producer is None:
                continue
            owner = owners.get(producer)
            if owner is not None and owner.stream == region.stream:
                continue  # same-stream FIFO provides the dependency
            if owner is not None or new_positions[producer] >= new_positions[region.ready_before]:
                raise ValueError(
                    'After-launch module inputs must be ready before its anchor '
                    'or produced earlier on the same module stream'
                )
    joins = defaultdict(list)
    for region in regions.values():
        for node in ordered[new_positions[region.nodes[-1]] + 1:]:
            consumer_region = owners.get(node)
            if consumer_region is not None and consumer_region.stream == region.stream:
                continue
            consumes_output = any(producers.get(obj) in region.nodes for obj in node.iobjs())
            # Without a proof that storage is disjoint, an in-place caller write
            # may alias a tensor the side stream still reads (e.g. reshape(multiref(x))).
            aliases_reader = region.stream != 'default' and isinstance(node, IRFwOperation) and _may_write(node)
            if consumes_output or aliases_reader:
                target = node if consumer_region is None else consumer_region.nodes[0]
                joins[target].append(region.key)
                # The caller joins before the first consumer forks. Later forks
                # inherit that wait; early captures were checked above.
                break
    return ordered, regions, dict(joins)


def has_backward_path(node, targets, producers):
    """Whether a differentiable activation edge leads back to one of the targets."""
    pending = [node]
    seen = {node}
    while pending:
        for value in pending.pop().iobjs():
            if not isinstance(value, IRTensor) or not value.requires_grad or value.is_attr():
                continue
            producer = producers.get(value)
            if producer in targets:
                return True
            if producer is not None and producer not in seen:
                seen.add(producer)
                pending.append(producer)
    return False


def checkpoint_rules(nodes, rules):
    """Select complete checkpoint regions and check their purity once."""
    selected = []
    named = [node for node in nodes if node.module_stack is not None]
    for rule in rules:
        if not rule.recompute_only:
            continue
        matches = [matching_module(node, rule.module) is not None for node in named]
        if not any(matches):
            continue
        if not all(matches):
            raise ValueError('A recompute stream rule must cover the whole checkpoint region')
        if selected and selected[0].stream != rule.stream:
            raise ValueError('Conflicting recompute streams for one checkpoint')
        if selected and rule.stream == 'default' and selected[0].recompute_saved_state != rule.recompute_saved_state:
            raise ValueError('Caller-stream state rebuilding cannot share its checkpoint with prefetch')
        selected.append(rule)
    if selected:
        local_updates = _local_dict_updates(nodes)
        unsafe = [node for node in nodes if _unsafe(node) and not _local_adapter(node) and node not in local_updates]
        if unsafe:
            signatures = ', '.join(dict.fromkeys(node.signature for node in unsafe))
            raise ValueError(f'Recompute streams require pure operations and local adapters: {signatures}')
    return tuple(selected)


def checkpoint_stream(nodes, rules):
    selected = checkpoint_rules(nodes, normalize_module_stream_rules(rules))
    return selected[0].stream if selected else None


def _local_dict_updates(nodes):
    """Recognize kwargs built afresh inside a complete checkpoint invocation.

    A literal dict is emitted as a new Python dict on every execution. The
    runtime setitem returns that same dict, so a chain of direct updates also
    stays local. Neither constant IRObjects nor dictionaries reached through
    getitem establish ownership: those may alias caller state. Tensor writes,
    nested dictionary writes and arbitrary user-defined keys remain rejected.
    This proof is deliberately limited to recomputation, which keeps the
    original forward order and recreates the whole checkpoint's local state.
    """
    owned, updates = set(), set()
    for node in nodes:
        if (
            node.signature != 'nnscaler.runtime.function.setitem'
            or len(node.inputs()) != 3
            or len(node.outputs()) != 1
        ):
            continue
        target, key, _ = node.inputs()
        if type(key) not in (str, int):
            continue
        if type(target) is dict or (isinstance(target, IRObject) and target in owned):
            updates.add(node)
            owned.add(node.output(0))
    return updates
