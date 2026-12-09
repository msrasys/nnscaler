# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler import register_op
from nnscaler.flags import CompileFlag
from nnscaler.graph.tracer.trace_strategy import ReuseCacheStrategy

_fake_calls = []


def _pure_fake(x, weight):
    _fake_calls.append(1)
    return torch.zeros_like(x, requires_grad=torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad))


@register_op('n, n -> n', fake_fn=_pure_fake, fake_fn_on_cpu=True, fake_fn_cacheable=True)
def _runtime_multiply(x, weight):
    return x * weight


def test_registered_cache_keeps_real_graph_arguments(monkeypatch):
    from nnscaler.flags import CompileFlag
    from nnscaler.graph.parser.converter import to_fx_graph

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.ones(8))
            self.w2 = torch.nn.Parameter(torch.full((8,), 2.))

        def forward(self, x):
            return _runtime_multiply(x, self.w1), _runtime_multiply(x, self.w2)

    monkeypatch.setattr(CompileFlag, 'trace_strategy', 'reuse_cache')
    _fake_calls.clear()
    model, x = Model(), torch.arange(8.)
    graph = to_fx_graph(model, {'x': x})
    assert len(_fake_calls) == 1
    calls = [node for node in graph.graph.nodes if node.op == 'call_function']
    assert len(calls) == 2 and all(node.target is _runtime_multiply for node in calls)
    actual = graph(x)
    torch.testing.assert_close(actual, model(x))
    torch.testing.assert_close(actual[0], x)
    torch.testing.assert_close(actual[1], x * 2)


@pytest.mark.parametrize('location', ['positional', 'nested_positional', 'nested_keyword'])
def test_cpu_fake_distinguishes_input_storage_offsets(monkeypatch, location):
    monkeypatch.setattr(CompileFlag, 'cache_cpu_fake_outputs', True)
    strategy = ReuseCacheStrategy(None)
    calls = []

    def fake(value):
        x = value if location == 'positional' else value['views'][0]
        calls.append(x.storage_offset())
        return torch.zeros(x.storage_offset() + 1)

    def run(view):
        value = view if location == 'positional' else {'views': [view]}
        args, kwargs = ((), {'value': value}) if location == 'nested_keyword' else ((value,), {})
        return strategy.run_cpu_fake(fake, args, kwargs, cacheable=True)[0]

    base = torch.arange(8.)
    first, second = run(base[:4]), run(base[1:5])
    assert first.shape == (1,)
    assert second.shape == (2,)
    # Equal metadata should still reuse outputs across distinct allocations.
    other = torch.full((8,), 42.)
    assert run(other[:4]) is first
    assert run(other[1:5]) is second
    assert calls == [0, 1]


@pytest.mark.parametrize('mutation', ['add_', 'requires_grad_', 'transpose_'])
def test_mutated_fake_outputs_are_not_served_again(mutation):
    strategy = ReuseCacheStrategy(None)
    x = torch.ones(3, 5)

    def fake(x):
        return torch.zeros_like(x), torch.zeros(1)

    first, _, _ = strategy.run_cpu_fake(fake, (x,), {}, cacheable=True)
    args = {'add_': (3,), 'requires_grad_': (True,), 'transpose_': (0, 1)}[mutation]
    getattr(first[0], mutation)(*args)
    second, _, _ = strategy.run_cpu_fake(fake, (x,), {}, cacheable=True)
    assert first[0] is not second[0]
    assert second[0].shape == x.shape and not second[0].requires_grad
    assert second[0].count_nonzero() == 0


def test_updating_registered_fake_requires_explicit_purity_for_replacement(monkeypatch):
    from nnscaler import update_op
    from nnscaler.graph.parser.converter import _customized_leaf_functions
    from nnscaler.graph.parser.register import CustomizedOps

    signature = f'{__name__}._runtime_multiply'
    for mapping in (CustomizedOps.kOpFakeRuntime, CustomizedOps.kOpFakeRuntimeCPU,
                    CustomizedOps.kOpFakeRuntimeCacheable):
        monkeypatch.setitem(mapping, signature, mapping[signature])
    with pytest.raises(ValueError, match='requires fake_fn_on_cpu'):
        update_op(_runtime_multiply, fake_fn_on_cpu=False, fake_fn_cacheable=True)
    assert _customized_leaf_functions()[_runtime_multiply].fake_fn_cacheable

    update_op(_runtime_multiply, fake_fn=lambda x, weight: x)
    leaf = _customized_leaf_functions()[_runtime_multiply]
    assert not leaf.fake_fn_on_cpu and not leaf.fake_fn_cacheable
    update_op(_runtime_multiply, fake_fn_on_cpu=True)
    leaf = _customized_leaf_functions()[_runtime_multiply]
    assert leaf.fake_fn_on_cpu and not leaf.fake_fn_cacheable
    update_op(_runtime_multiply, fake_fn=None)
    with pytest.raises(ValueError, match='requires fake_fn'):
        update_op(_runtime_multiply, fake_fn_on_cpu=True)
