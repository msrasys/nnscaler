# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import copy
import ast
from itertools import product

import pytest
import torch

from nnscaler import ComputeConfig, ModuleStreamRule, parallelize, register_op
from nnscaler.runtime.async_op import AsyncResult, register_async_op
from nnscaler.parallel import _load_parallel_module_class
from nnscaler.runtime.backward import apply_async_backward, capture_async_backward, finish_async_backward
from nnscaler.runtime.checkpoint_prefetch import Prefetch
from .test_module_streams import Branch, SerialStreams
from .test_weight_backward_streams import CooperativeLayer, ready_anchor
from ..utils import replace_all_device_with, new_empty


def test_only_running_prefetch_requires_saved_tensor_hook_inspection(tmp_path, monkeypatch):
    monkeypatch.delattr(torch._C._autograd, '_top_saved_tensors_default_hooks', raising=False)
    for rules in ((), (ModuleStreamRule('side', stream='default', launch_after='*.anchor'),),
                  (ModuleStreamRule('inner', stream='default', recompute_only=True, recompute_saved_state=True),)):
        ComputeConfig(1, 1, module_streams=rules)
    prefetch = ModuleStreamRule('inner', stream='default', recompute_only=True, recompute_prefetch_on='*.anchor')
    config = ComputeConfig(1, 1, module_streams=(prefetch,))
    path = tmp_path / 'compute_config.pt'
    ComputeConfig.safe_dump_to_file(config, path)
    assert ComputeConfig.safe_load_from_file(path, return_none_on_error=False) == config
    with pytest.raises(RuntimeError, match='Checkpoint prefetch requires saved-tensor hook inspection'):
        Prefetch('default', 1024).contexts(())


class Anchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value):
        ctx.point = capture_async_backward()
        return value

    @staticmethod
    def backward(ctx, grad):
        if ctx.point is not None:
            ctx.point.record_ready()
        return finish_async_backward(ctx.point, lambda: None, (grad * 2, None))


@register_op('n h -> n h')
def prefetch_anchor(x):
    return apply_async_backward(Anchor, x, x.detach() * 2)


def submit(x):
    return AsyncResult(x.detach() * 2, lambda: None)


def complete(value, x):
    return apply_async_backward(Anchor, x, value)


register_async_op(prefetch_anchor, submit=submit, complete=complete, supports_backward=True)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Branch()

    def forward(self, x):
        return prefetch_anchor(self.layer(x).sin())


class Model(Block):
    def __init__(self):
        super().__init__()
        self.other = Branch()

    def forward(self, x):
        return super().forward(x) + self.other(x)


class Repeated(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()

    def forward(self, x):
        return self.block(self.block(x))


def policy(graph, config):
    from nnscaler.policies import pas_dp
    groups = {}
    for node in graph.nodes():
        for path in node.module_stack or ():
            if path.split('.')[-1] == 'layer':
                groups.setdefault((path, (node.module_call_stack or {}).get(path)), []).append(node)
                break
    for nodes in groups.values():
        graph.recompute(nodes)
    return pas_dp(graph, config)


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('phase', ['forward', 'backward'])
@pytest.mark.parametrize('repeated,other_stream,workers', [(False, False, 1), (False, True, 2), (True, False, 2)])
def test_prefetch_preserves_generated_math_and_invocation_lifetimes(tmp_path, monkeypatch, phase, repeated, other_stream, workers):
    monkeypatch.setattr('nnscaler.runtime.stream.ModuleStreams', SerialStreams)
    points = []
    original_init = Prefetch.__init__
    def initialize(point, *args):
        original_init(point, *args)
        points.append(point)
    monkeypatch.setattr(Prefetch, '__init__', initialize)
    model = Repeated() if repeated else Model()
    reference = copy.deepcopy(model)
    rules = [ModuleStreamRule('*.layer' if repeated else 'layer', stream='default', recompute_only=True,
                               recompute_prefetch_on='*.prefetch_anchor', recompute_prefetch_phase=phase)]
    if other_stream:
        rules.append(ModuleStreamRule('other', launch_after='*.prefetch_anchor'))
    instance = f'prefetch_{phase}_{repeated}_{other_stream}_{workers}'
    parallelize(model, {'x': torch.randn(4, 8, requires_grad=True)}, policy,
                ComputeConfig(1, 1, module_streams=rules), gen_savedir=tmp_path,
                instance_name=instance, codegen_workers=workers, load_module=False)
    source = next(tmp_path.rglob('gencode0.py')).read_text()
    ast.parse(source)
    assert 'checkpoint_prefetch.Prefetch(' in source and '.contexts(' in source
    cls = _load_parallel_module_class(type(model), gen_savedir=tmp_path, instance_name=instance, rank=0)
    generated = new_empty(cls, device='cpu', init_params=True)
    x = torch.randn(4, 8, requires_grad=True)
    rx = x.detach().clone().requires_grad_()
    actual, expected = generated(x), reference(rx)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, rx.grad)
    for name, parameter in generated.named_parameters():
        torch.testing.assert_close(parameter.grad, reference.get_parameter(generated.fullmap[name].orig_name).grad)
    assert len(points) == (2 if repeated else 1)
    assert all(point.stats['launched'] == point.stats['reused'] == 1 and point.budget.used == 0 for point in points)


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('branch,phase,weight', [
    *product((False, True), (None, 'backward'), (False, True)),
    (False, 'forward', True), (True, 'forward', True),
])
def test_independent_async_policies(tmp_path, branch, phase, weight):
    class TwoAnchors(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = CooperativeLayer()
            self.side = Branch()

        def forward(self, x):
            y = prefetch_anchor(self.layer(ready_anchor(x)))
            return y + self.side(x)

    rules = []
    if branch:
        rules.append(ModuleStreamRule('side', stream='default', launch_after='*.ready_anchor',
                                      overlap_backward=True, backward_on='*.prefetch_anchor'))
    if phase:
        rules.append(ModuleStreamRule('layer', stream='default', recompute_only=True,
                                      recompute_prefetch_on='*.prefetch_anchor', recompute_prefetch_phase=phase))
    if weight:
        rules.append(ModuleStreamRule('layer', stream='default', operators='*.cooperative_linear',
                                      weight_backward_only=True, backward_on='*.ready_anchor'))
    model = TwoAnchors()
    reference = copy.deepcopy(model)
    instance = f'composed_{branch}_{phase}_{weight}'
    x = torch.randn(4, 8, requires_grad=True)
    parallelize(model, {'x': x}, policy, ComputeConfig(1, 1, module_streams=rules),
                gen_savedir=tmp_path, instance_name=instance, load_module=False)
    source = next(tmp_path.rglob('gencode0.py')).read_text()
    assert ('CallerBackwardWindow(' in source) == branch
    assert ('_module_streams.submit(' in source) == (branch or phase == 'forward')
    assert ('checkpoint_prefetch.Prefetch(' in source) == bool(phase)
    assert ('WeightGradientAccumulator(' in source) == weight
    assert 'ckpt.checkpoint(' in source
    generated = new_empty(_load_parallel_module_class(TwoAnchors, gen_savedir=tmp_path, rank=0, instance_name=instance),
                          device='cpu', init_params=True)
    ref_x = x.detach().clone().requires_grad_()
    actual, expected = generated(x), reference(ref_x)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, ref_x.grad)
    for name, parameter in generated.named_parameters():
        torch.testing.assert_close(parameter.grad, reference.get_parameter(generated.fullmap[name].orig_name).grad)
