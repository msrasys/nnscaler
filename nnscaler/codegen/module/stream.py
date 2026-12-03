# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Emit dependency-checked module branches and their CUDA stream boundaries."""

from collections import defaultdict

from nnscaler.codegen.lifecycle import LifeCycle
from nnscaler.codegen.syntax.blocks import Block
from nnscaler.ir.adapter import IRAdapter
from nnscaler.ir.cten import IRTensor


def _record_parameter_streams(codegen, plan):
    nodes, regions = plan.nodes, plan.regions
    streams = {node: region.stream for region in regions.values() for node in region.nodes}
    for node in nodes:
        origins = set()
        for value in node.iobjs():
            if isinstance(value, IRTensor) and value.is_param():
                origins.add(codegen.tensor_name(value))
            origins.update(codegen.module_parameter_origins.get(value, ()))
        multiref = node.name == 'multiref' and node.kwargs.get('clone_level', 0) == 0
        if not multiref:
            weight = plan.weights.get(node)
            gradient_stream = weight.stream if weight else None
            # Only a cooperative dW has exclusive control of gradient writes.
            # An ordinary caller-stream use must still disqualify a tied leaf.
            if gradient_stream == 'default' and not weight.direct:
                gradient_stream = None
            forward_stream = streams.get(node)
            affinity = gradient_stream or (None if forward_stream == 'default' else forward_stream)
            for name in origins:
                codegen.module_parameter_uses.setdefault(name, set()).add(affinity)
        if (
            multiref
            or isinstance(node, IRAdapter)
            or node.signature.rsplit('.', 1)[-1]
            in (
                'view',
                'view_as',
                'reshape',
                'detach',
                'contiguous',
                'to',
                'float',
                'half',
                'bfloat16',
                'identity',
                'transpose',
                'permute',
                't',
            )
        ):
            for output in node.oobjs():
                codegen.module_parameter_origins[output] = origins


def emit_module_streams(codegen, segment, runtime_devid, plan):
    nodes, regions, joins = plan.nodes, plan.regions, plan.joins
    _record_parameter_streams(codegen, plan)
    weight_names = {}
    weight_anchors = defaultdict(list)
    for node, placement in plan.weights.items():
        if placement.anchor is not None:
            weight_names[node] = f'_weight_region_{len(weight_names)}'
            weight_anchors[placement.anchor].append(node)
    ready_at, prefetch_forward = defaultdict(list), defaultdict(list)
    prefetch_names = {}
    for gid, checkpoint in plan.checkpoints.items():
        rule = checkpoint.prefetch_rule
        if rule is not None:
            key = prefetch_names[gid] = f'_checkpoint_prefetch_{len(prefetch_names)}'
            launches = prefetch_forward if rule.recompute_prefetch_phase == 'forward' else ready_at
            launches[checkpoint.anchor].append(key)
    if not regions and not weight_names and not prefetch_names:
        return codegen._emit_segment_nodes(segment, nodes, runtime_devid, stream_plan=plan)

    codegen.rank_has_module_streams = True
    deferred = plan.deferred
    finish_after, pending_names = {}, {}
    lifetime_nodes = list(nodes)
    for index, (anchor, after_regions) in enumerate(deferred.items()):
        after_nodes = [node for region in after_regions for node in region.nodes]
        position = nodes.index(anchor)
        if nodes[position + 1:position + 1 + len(after_nodes)] != after_nodes:
            raise ValueError('Async after-launch regions must immediately follow their anchor')
        if after_nodes:
            lifetime_nodes.remove(anchor)
            lifetime_nodes.insert(lifetime_nodes.index(after_nodes[-1]) + 1, anchor)
            finish_after[after_regions[-1].key] = anchor
        pending_names[anchor] = f'_async_operator_{index}'
    lifetime = LifeCycle(lifetime_nodes, segment.inputs(), segment.outputs())
    starts = {region.nodes[0]: region for region in regions.values()}
    owners = {node: region for region in regions.values() for node in region.nodes}
    captures, backwards = defaultdict(list), defaultdict(list)
    for region in regions.values():
        if region.ready_before is not None and region.stream != 'default':
            captures[region.ready_before].append(region.key)
        if region.overlap_backward:
            backwards[region.backward_anchor].append(region)
    # A checkpoint must join before entering, even if only an internal node
    # consumes the branch output. Its local tensor names are not visible here.
    checkpoint_starts = {}
    for node in nodes:
        if node.recompute is not None:
            checkpoint_starts.setdefault(node.recompute, node)
    waits = defaultdict(list)
    for node, keys in joins.items():
        waits[checkpoint_starts.get(node.recompute, node)].extend(key for key in keys if regions[key].stream != 'default')

    def names(objects):
        return codegen.tuple_name(objects, prefix_attr='self.')

    def emit(group):
        return codegen._emit_segment_nodes(
            segment,
            group,
            runtime_devid,
            lifetime,
            release_unused=False,
            weight_regions=weight_names,
            checkpoint_prefetch=prefetch_names, stream_plan=plan,
        )

    body = []
    for gid, key in prefetch_names.items():
        rule = plan.checkpoints[gid].prefetch_rule
        body.extend([
            f'{key} = nnscaler.runtime.checkpoint_prefetch.Prefetch('
            f'{rule.stream!r}, {rule.recompute_prefetch_bytes})',
            f'_prefetch_regions.append({key})',
        ])
    unused = lifetime.release_tensors_after_line(-1)
    if unused:
        body.append(codegen.emit_release(unused))
    pending = []

    async_codes = {}

    def async_code(node, *, submit):
        if node not in async_codes:
            async_codes[node] = codegen._emit_async_node(node, pending_names[node], runtime_devid, lifetime)
        return async_codes[node][0 if submit else 1]

    def emit_anchor(node, *, prepared=False):
        if prepared:
            body.extend(f'{key}.prefetch()' for key in prefetch_forward.get(node, ()))
        retained = [f'_{region.key}_backward_outputs' for region in backwards.get(node, ())]
        contexts = list(ready_at.get(node, ()))
        for weight_node in weight_anchors.get(node, ()):
            name = weight_names[weight_node]
            weight = plan.weights[weight_node]
            parameters = tuple(dict.fromkeys(v for v in weight_node.iobjs()
                               if isinstance(v, IRTensor) and v.is_param() and v.requires_grad))
            body.append(f'{name} = nnscaler.WeightGradientAccumulator({weight.stream!r}, '
                        f'{names(parameters)}, defer_until_backward=True, '
                        f'direct_parameter_grads={weight.direct!r})')
            body.append(f'_weight_regions.append({name})')
            value = next(v for v in node.iobjs()
                         if isinstance(v, IRTensor) and v.requires_grad and not v.is_attr())
            value = codegen.tensor_name(value)
            body.append(f'{value} = {name}.after_backward({value})')
            contexts.append(f'{name}.backward_point()')
        if retained:
            dependencies = '(' + ', '.join(f'*{name}' for name in retained) + ',)'
            contexts.append(f'nnscaler.runtime.backward.CallerBackwardWindow({dependencies})')
        codes = async_code(node, submit=False) if prepared else emit([node])
        if contexts:
            with Block(f'with {", ".join(contexts)}:') as block:
                block.insert_body(codes)
            body.extend(block.code)
        else:
            body.extend(codes)
        if prepared:
            body.append(f'del {pending_names[node]}')
        if retained:
            body.append('del ' + ', '.join(retained))

    def flush():
        if pending:
            body.extend(emit(pending))
            pending.clear()

    for node in nodes:
        if node in owners and node not in starts:
            continue
        if node in captures or node in waits:
            flush()
            body.extend(f'_module_streams.capture({key!r})' for key in captures.get(node, ()))
            body.extend(f'_module_streams.join({key!r})' for key in waits.get(node, ()))
        if node in deferred:
            flush()
            body.extend(async_code(node, submit=True))
            if not deferred[node]:
                emit_anchor(node, prepared=True)
            continue
        if node in backwards or node in weight_anchors:
            flush()
            emit_anchor(node)
            continue
        if node in starts:
            flush()
            region = starts[node]
            if region.overlap_backward:
                body.append(
                    f'_{region.key}_backward_boundaries = '
                    f'nnscaler.runtime.backward.backward_boundaries({names(region.inputs)})'
                )
            if region.stream == 'default':
                body.extend(emit(region.nodes))
            else:
                with Block(f'with _module_streams.fork({region.key!r}, {region.stream!r}, {names(region.inputs)}):') as block:
                    block.insert_body(emit(region.nodes))
                body.extend(block.code)
                caller = region.caller_outputs
                producer = tuple(obj for obj in region.outputs if obj not in caller)
                if caller:
                    body.append(f'_module_streams.publish({names(caller)})')
                if producer:
                    body.append(f'_module_streams.publish({names(producer)}, stream={region.stream!r})')
            if region.overlap_backward:
                dependencies = tuple(obj for obj in region.outputs if obj.requires_grad)
                body.append(f'nnscaler.runtime.backward.prioritize_backward('
                            f'{names(dependencies)}, _{region.key}_backward_boundaries)')
                body.append(f'del _{region.key}_backward_boundaries')
                body.append(f'_{region.key}_backward_outputs = {names(dependencies)}')
            if region.key in finish_after:
                emit_anchor(finish_after[region.key], prepared=True)
        elif node in ready_at:
            flush()
            emit_anchor(node)
        elif node not in owners:
            pending.append(node)
    flush()
    if regions or deferred:
        scope = 'ModuleStreams' if any(r.stream != 'default' for r in regions.values()) else 'AsyncOperators'
        with Block(f'with nnscaler.runtime.stream.{scope}() as _module_streams:') as block:
            block.insert_body(body)
        body = block.code
    if weight_names:
        with Block('with nnscaler.runtime.weight_accumulator.weight_backward_scopes() as _weight_regions:') as block:
            block.insert_body(body)
        body = block.code
    if prefetch_names:
        with Block('with nnscaler.runtime.checkpoint_prefetch.prefetch_scopes() as _prefetch_regions:') as block:
            block.insert_body(body)
        body = block.code
    return body
