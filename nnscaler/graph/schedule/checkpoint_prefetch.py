# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Resolve ordinary checkpoint replay and optional prefetch at an async anchor."""
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from nnscaler.ir.cten import IRCell

from .module_streams import ModuleStreamRule, checkpoint_rules, has_backward_path, matching_module, resolve_anchor


@dataclass
class CheckpointPlacement:
    rules: tuple[ModuleStreamRule, ...]
    prefetch_rule: Optional[ModuleStreamRule] = None
    anchor: Optional[IRCell] = None


def plan_checkpoints(nodes, rules):
    rules = [r for r in rules if r.recompute_only]
    if not rules:
        return {}
    if len({r.recompute_prefetch_bytes for r in rules if r.recompute_prefetch_on}) > 1:
        raise ValueError('Checkpoint prefetch rules must share one per-device budget')
    groups = defaultdict(list)
    positions = {node: i for i, node in enumerate(nodes)}
    producers = {value: node for node in nodes for value in node.oobjs()}
    for node in nodes:
        if node.recompute is not None:
            groups[node.recompute].append(node)
    plans = {}
    for gid, group in groups.items():
        selected = checkpoint_rules(group, rules)
        if not selected:
            continue
        plans[gid] = placement = CheckpointPlacement(selected)
        for rule in selected:
            if not rule.recompute_prefetch_on:
                continue
            if placement.prefetch_rule is not None:
                raise ValueError('A checkpoint may have only one prefetch anchor')
            if positions[group[-1]] - positions[group[0]] + 1 != len(group):
                raise ValueError('Checkpoint prefetch requires one contiguous replay region')
            sample = next(node for node in group if node.module_stack)
            path = matching_module(sample, rule.module)
            anchor = resolve_anchor(nodes, sample, path, rule.recompute_prefetch_on, set(group),
                                    include_selected=False, action='checkpoint prefetch')
            if anchor.recompute is not None or positions[anchor] <= positions[group[-1]]:
                raise ValueError(f'{path}: prefetch anchor must follow the complete checkpoint')
            if not has_backward_path(anchor, set(group), producers):
                raise ValueError(f'{path}: prefetch anchor must depend on this checkpoint')
            placement.prefetch_rule, placement.anchor = rule, anchor
    return plans
