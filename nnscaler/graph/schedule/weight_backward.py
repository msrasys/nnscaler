# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Resolve cooperative operators' weight-gradient placement."""
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Optional

from nnscaler.ir.cten import IRCell, IRTensor
from .module_streams import ModuleStreamRule, has_backward_path, matching_module, resolve_anchor


@dataclass
class WeightPlacement:
    stream: str
    direct: bool
    anchor: Optional[IRCell]
    rules: tuple[ModuleStreamRule, ...]


def plan_weight_backward(nodes, rules):
    positions = {node: i for i, node in enumerate(nodes)}
    producers = {value: node for node in nodes for value in node.oobjs()}
    weight_rules = [r for r in rules if r.weight_backward_only]
    result = {}
    if not weight_rules:
        return result
    for node in nodes:
        if (not any(isinstance(v, IRTensor) and v.requires_grad for v in node.oobjs())
                or not any(isinstance(v, IRTensor) and v.is_param() and v.requires_grad for v in node.iobjs())):
            continue
        selected = []
        anchor = None
        for rule in weight_rules:
            path = matching_module(node, rule.module)
            if path is None or not any(fnmatchcase(node.signature, sig) for sig in rule.operators):
                continue
            if selected and selected[0].stream != rule.stream:
                raise ValueError('Conflicting weight-gradient streams for an operator')
            if selected and selected[0].accumulate_weight_grads != rule.accumulate_weight_grads:
                raise ValueError('Conflicting weight-gradient accumulation rules')
            selected.append(rule)
            if rule.backward_on is None:
                continue
            target = resolve_anchor(nodes, node, path, rule.backward_on, {node},
                                    include_selected=True, action='weight backward')
            if anchor is not None and anchor is not target:
                raise ValueError(f'{path}: conflicting weight backward anchors')
            anchor = target
        if not selected:
            continue
        if anchor is not None:
            first = next(n for n in nodes if n.recompute == node.recompute) if node.recompute is not None else node
            if anchor.recompute is not None or positions[anchor] >= positions[first]:
                raise ValueError('Weight backward anchor must precede the whole compute/checkpoint region')
            if not any(isinstance(v, IRTensor) and v.requires_grad and not v.is_attr() for v in anchor.iobjs()):
                raise ValueError('Weight backward anchor needs a differentiable input')
            if not has_backward_path(node, {anchor}, producers):
                raise ValueError('Weight backward anchor must be a differentiable upstream dependency')
        result[node] = WeightPlacement(selected[0].stream, selected[0].accumulate_weight_grads, anchor, tuple(selected))
    return result
