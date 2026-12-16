# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""The result of resolving the stream policy for one materialized segment."""
from collections import Counter
from dataclasses import dataclass

from nnscaler.ir.cten import IRCell
from .checkpoint_prefetch import CheckpointPlacement, plan_checkpoints
from .module_streams import ModuleStreamRule, ModuleStreamRegion, plan_module_streams
from .weight_backward import WeightPlacement, plan_weight_backward


@dataclass
class SegmentStreamPlan:
    nodes: list[IRCell]
    regions: dict[str, ModuleStreamRegion]
    joins: dict[IRCell, list[str]]
    weights: dict[IRCell, WeightPlacement]
    checkpoints: dict[int, CheckpointPlacement]
    deferred: dict[IRCell, list[ModuleStreamRegion]]
    hits: Counter[ModuleStreamRule]

    @classmethod
    def resolve(cls, segment, rules, backend):
        nodes, regions, joins = plan_module_streams(segment.nodes(), segment.oobjs(), rules)
        weights = plan_weight_backward(nodes, rules)
        checkpoints = plan_checkpoints(nodes, rules)
        moved = {node for region in regions.values() for node in region.nodes}
        hits = Counter()
        deferred = {}
        for region in regions.values():
            hits[region.rule] += 1
            if region.overlap_backward:
                backend.async_op(region.backward_anchor.signature, backward=True)
            after = region.ready_before
            if after is not None and backend.async_op(after.signature, required=region.stream == 'default'):
                deferred.setdefault(after, []).append(region)
        for node, weight in weights.items():
            hits.update(weight.rules)
            anchor = weight.anchor
            if anchor is not None:
                backend.async_op(anchor.signature, backward=True)
                if node in moved or anchor in moved:
                    raise ValueError('Weight backward anchors and cooperative operators cannot also move forward streams')
        for gid, checkpoint in checkpoints.items():
            rule = checkpoint.prefetch_rule
            if rule is not None:
                anchor = checkpoint.anchor
                backend.async_op(anchor.signature, backward=rule.recompute_prefetch_phase == 'backward')
                if anchor in moved or any(node.recompute == gid for node in moved):
                    raise ValueError('Checkpoint prefetch cannot also move its checkpoint or anchor forward')
                if rule.recompute_prefetch_phase == 'forward':
                    deferred.setdefault(anchor, [])
        return cls(nodes, regions, joins, weights, checkpoints, deferred, hits)
