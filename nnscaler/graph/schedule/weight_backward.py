# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Bind cooperative dW regions to an earlier asynchronous backward anchor."""

from fnmatch import fnmatchcase

from nnscaler.ir.cten import IRTensor
from .module_streams import has_backward_path, normalize_module_stream_rules, weight_rule_path


def plan_weight_backward(nodes, rules):
    positions = {node: i for i, node in enumerate(nodes)}
    producers = {value: node for node in nodes for value in node.oobjs()}
    result = {}
    for rule in normalize_module_stream_rules(rules):
        if not (rule.weight_backward_only and rule.backward_on):
            continue
        for node in nodes:
            path = weight_rule_path(node, rule)
            if path is None:
                continue
            stack = list(node.module_stack)
            parents = list(reversed(stack[:stack.index(path) + 1]))
            if not parents or parents[-1] != '':
                parents.append('')
            candidates = []
            for parent in parents:
                call = (node.module_call_stack or {}).get(parent)
                candidates = [anchor for anchor in nodes if anchor is not node
                              and fnmatchcase(anchor.signature, rule.backward_on)
                              and (not parent or parent in (anchor.module_stack or {}))
                              and (call is None or (anchor.module_call_stack or {}).get(parent) == call)]
                if candidates:
                    break
            if len(candidates) != 1:
                raise ValueError(f'{path}: expected one weight backward anchor, found {len(candidates)}')
            anchor = candidates[0]
            first = next(n for n in nodes if n.recompute == node.recompute) if node.recompute is not None else node
            if anchor.recompute is not None or positions[anchor] >= positions[first]:
                raise ValueError(f'{path}: weight backward anchor must precede the whole compute/checkpoint region')
            if not any(isinstance(v, IRTensor) and v.requires_grad and not v.is_attr() for v in anchor.iobjs()):
                raise ValueError(f'{path}: weight backward anchor needs a differentiable input')
            if not has_backward_path(node, {anchor}, producers):
                raise ValueError(f'{path}: weight backward anchor must be a differentiable upstream dependency')
            if node in result and result[node] != (anchor, rule.stream):
                raise ValueError(f'{path}: conflicting weight backward anchors')
            result[node] = (anchor, rule.stream)
    return result
