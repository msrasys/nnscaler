#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import pytest
import torch
import torch.nn as nn

import nnscaler

from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
from nnscaler.policies import get_pas_ops
from nnscaler.policies.yaml.selector import Selector, _resolve_indices
from tests.utils import replace_all_device_with


class CustomEmbedding(nn.Embedding):
    pass


class ReusedBlock(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return torch.relu(self.fc(x))


class ToyModel(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.emb = CustomEmbedding(16, dim)
        self.blocks = nn.ModuleList([ReusedBlock(dim), ReusedBlock(dim)])

    def forward(self, idx):
        x = self.emb(idx)
        # Universal-loop style: blocks[0] is called twice in a row.
        for _ in range(2):
            x = self.blocks[0](x)
        x = self.blocks[1](x)
        return x.sum()


class RegionModel(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        for _ in range(2):
            with nnscaler.region('body'):
                x = self.fc(x)  # inside the fc module
                with nnscaler.region('inner'):
                    x = torch.relu(x)  # inside the root module
        return x.sum()


def _trace_ops(model, inputs, tmp_path):
    with replace_all_device_with('cpu'):
        traced = to_fx_graph(model, inputs)
        graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
        return get_pas_ops(graph)


@pytest.fixture
def ops(tmp_path):
    with replace_all_device_with('cpu'):
        inputs = {'idx': torch.randint(0, 16, (2, 4))}
        traced = to_fx_graph(ToyModel(), inputs)
        graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
        return get_pas_ops(graph)


def _select(ops, **spec):
    return Selector.from_dict(spec).select(ops)


def test_module_matching(ops):
    emb_ops = _select(ops, module_type='CustomEmbedding')
    assert emb_ops and all('embedding' in op.signature for op in emb_ops)
    # A short name also matches subclasses: `Embedding` is the name of a base of CustomEmbedding.
    assert _select(ops, module_type='Embedding') == emb_ops
    # Dotted names are imported, so a re-exported base class matches by identity,
    # and like isinstance a module class matches its subclasses; exclude drops them.
    assert _select(ops, module_type='torch.nn.Embedding') == emb_ops
    assert _select(ops, module_type='torch.nn.Embedding', exclude={'module_type': 'CustomEmbedding'}) == []
    assert _select(ops, module_type=[f'{__name__}.CustomEmbedding']) == emb_ops
    assert Selector(module_type=(CustomEmbedding,)).select(ops) == emb_ops

    block_ops = _select(ops, module_type='ReusedBlock')
    assert len(block_ops) == 6
    assert _select(ops, module_path='blocks.1*') == block_ops[4:]
    assert _select(ops, module_type='ReusedBlock', signature='*relu') == block_ops[1::2]
    assert _select(ops, param='blocks.0.*') == block_ops[0:4:2]
    # Keyword and nested parameter inputs (via iobjs()) are matched too.
    from nnscaler.ir.operator import IRFwOperation
    from nnscaler.ir.tensor import IRFullTensor
    kw_param = IRFullTensor((4, 4), name='custom.kw_weight', requires_grad=True).as_param().tosub()
    kw_op = IRFwOperation('kw_op', 'custom.kw_op', inputs=[], num_outputs=0, weight=kw_param)
    assert _select([kw_op], param='*.kw_weight') == [kw_op]
    assert _select(ops, module_type='ReusedBlock', exclude={'signature': '*relu'}) == block_ops[::2]
    # A nested exclude takes ops back: blocks minus (blocks.0 minus relus).
    nested = {'module_path': 'blocks.0', 'exclude': {'signature': '*relu'}}
    assert _select(ops, module_type='ReusedBlock', exclude=nested) == block_ops[1:4:2] + block_ops[4:]

    # `comment` globs match the traced source comment; ops without a comment do not match.
    assert _select(ops, module_type='ReusedBlock', signature='*relu', comment='*torch.relu*') == block_ops[1::2]
    assert _select(ops, comment=['*x.sum()*', '*missing*']) == [ops[-1]]
    assert _select([kw_op], comment='*') == []


def test_calls_separate_repeated_module_calls(ops):
    selector = Selector.from_dict({'module_type': 'ReusedBlock'})
    calls = selector.group_calls(ops)
    assert [len(c) for c in calls] == [2, 2, 2]
    assert [selector.call_key(c[0]).fqn for c in calls] == ['blocks.0', 'blocks.0', 'blocks.1']

    block_ops = selector.select(ops)
    # Ops of one call stay one call when non-matched ops separate them.
    assert _select(ops, module_type='ReusedBlock', signature=['*linear', '*relu'], runs=1) == block_ops[2:4]
    assert _select(ops, module_path='blocks.0', runs=1) == block_ops[2:4]
    # Calls are numbered per instance: blocks.0 has calls 0 and 1, blocks.1 only call 0.
    assert _select(ops, module_type='ReusedBlock', runs=0) == block_ops[:2] + block_ops[4:]
    assert _select(ops, module_type='ReusedBlock', runs=1) == block_ops[2:4]
    assert _select(ops, module_type='ReusedBlock', runs=[0, -1]) == block_ops
    assert _select(ops, module_type='ReusedBlock', runs='1:') == block_ops[2:4]


def test_region_selects_marked_code(tmp_path):
    ops = _trace_ops(RegionModel(), {'x': torch.randn(2, 8, requires_grad=True)}, tmp_path)
    body = _select(ops, region='body')
    assert [op.name for op in body] == ['linear', 'relu'] * 2
    assert [op.name for op in _select(ops, region=['inner', 'missing'])] == ['relu'] * 2
    # One run of a region is one call, although its ops are in different modules.
    selector = Selector.from_dict({'region': 'body'})
    assert [len(c) for c in selector.group_calls(ops)] == [2, 2]
    assert _select(ops, region='body', runs=-1) == body[2:]
    assert _select(ops, region='body', exclude={'region': 'inner'}) == body[::2]


def test_resolve_indices():
    assert _resolve_indices(None, 4, 'x') == set()
    assert _resolve_indices([0, -1, 9], 4, 'x') == {0, 3}
    assert _resolve_indices('::2', 5, 'x') == {0, 2, 4}
    assert _resolve_indices(['0:2', '-1'], 8, 'x') == {0, 1, 7}
    for bad in ('1:2:3:4', '0:50%', 'last'):
        with pytest.raises(ValueError, match='invalid index or slice'):
            _resolve_indices(bad, 4, 'x')
    with pytest.raises(ValueError, match='items must be'):
        _resolve_indices(True, 4, 'x')


def test_selector_rejects_bad_specs(ops):
    with pytest.raises(ValueError, match='Unknown keys'):
        Selector.from_dict({'module': 'ReusedBlock'})
    with pytest.raises(ValueError, match='must be a non-empty string'):
        Selector.from_dict({'signature': ''})
    with pytest.raises(ValueError, match='before pipeline stages are assigned'):
        _select(ops, stages=0)
    # A dotted name that cannot be imported could never match, so it is an error.
    for name in ('torch.nn.Embeding', 'not_installed_pkg.Block', '.Block'):
        with pytest.raises(ValueError, match=f"cannot import class '{name}'"):
            Selector.from_dict({'module_type': name})
    with pytest.raises(ValueError, match='is not a class'):
        Selector.from_dict({'module_type': 'torch.relu'})
    with pytest.raises(ValueError, match='runs counts the runs of the modules or regions'):
        Selector.from_dict({'signature': '*relu', 'runs': 0})
