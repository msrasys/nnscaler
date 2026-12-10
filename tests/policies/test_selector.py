#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import pytest
import torch
import torch.nn as nn

from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
from nnscaler.policies import (
    InputParamSpec,
    NodeSelector,
    get_pas_ops,
    group_calls,
    select_nodes,
)
from tests.utils import replace_all_device_with


class MoEExpert(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.proj(x)


class MoE(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.gate = nn.Linear(dim, dim, bias=False)
        self.expert = MoEExpert(dim)

    def forward(self, x):
        return self.expert(self.gate(x))


class CustomEmbedding(nn.Embedding):
    pass


class ReusedBlock(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return torch.nn.functional.relu(self.fc(x))


class ToyModel(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.emb = CustomEmbedding(16, dim)
        self.blocks = nn.ModuleList([ReusedBlock(dim), ReusedBlock(dim)])
        self.moe = MoE(dim)

    def forward(self, idx):
        x = self.emb(idx)
        # Universal-loop style repeated calls on blocks[0], then blocks[1]
        for _ in range(2):
            x = self.blocks[0](x)
        x = self.blocks[1](x)
        x = self.moe(x)
        return x.sum()


@replace_all_device_with('cpu')
def _trace_toy(tmp_path):
    inputs = {'idx': torch.randint(0, 16, (2, 4))}
    traced = to_fx_graph(ToyModel(), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    return get_pas_ops(graph)


def test_selector_module_type_segment_and_subclass(tmp_path):
    ops = _trace_toy(tmp_path)

    # Exact short class name: MoEExpert must NOT accidentally match MoE (and vice versa)
    expert_ops = select_nodes(ops, NodeSelector.from_dict({'module_type': 'MoEExpert'}))
    assert len(expert_ops) == 1
    assert expert_ops[0].input(1).name.endswith('moe.expert.proj.weight')

    # Exclude MoEExpert inside MoE -> only gate linear remains
    moe_only = select_nodes(
        ops,
        NodeSelector.from_dict({
            'module_type': 'MoE',
            'exclude': {'module_type': 'MoEExpert'},
        }),
    )
    assert len(moe_only) == 1
    assert moe_only[0].input(1).name.endswith('moe.gate.weight')

    # Subclass matching for Embedding
    emb_strict = select_nodes(ops, NodeSelector.from_dict({'module_type': 'Embedding'}))
    assert emb_strict == []
    emb_sub = select_nodes(
        ops,
        NodeSelector.from_dict({'module_type': 'Embedding', 'include_subclass': True}),
    )
    assert len(emb_sub) == 1


def test_selector_module_path_input_param_and_calls(tmp_path):
    ops = _trace_toy(tmp_path)

    # module_path glob matches segment boundaries
    b0_ops = select_nodes(ops, NodeSelector.from_dict({'module_path': 'blocks.0.**'}))
    assert len(b0_ops) == 4  # 2 repeated calls * (linear + relu)

    # group_calls separates the 2 repeated invocations of blocks.0 plus 1 call of blocks.1
    block_groups = group_calls(ops, NodeSelector.from_dict({'module_type': 'ReusedBlock'}))
    assert len(block_groups) == 3
    assert [len(g) for g in block_groups] == [2, 2, 2]

    # calls selector: slice, negative index, and percentage
    first_two = select_nodes(ops, NodeSelector.from_dict({'module_type': 'ReusedBlock', 'calls': '0:2'}))
    assert first_two == block_groups[0] + block_groups[1]

    last_one = select_nodes(ops, NodeSelector.from_dict({'module_type': 'ReusedBlock', 'calls': -1}))
    assert last_one == block_groups[2]

    first_half = select_nodes(ops, NodeSelector.from_dict({'module_type': 'ReusedBlock', 'calls': '50%'}))
    assert first_half == block_groups[0]

    # input_param matching
    gate_ops = select_nodes(
        ops,
        NodeSelector.from_dict({'input_param': {'input': 1, 'name': '**.gate.weight'}}),
    )
    assert len(gate_ops) == 1
    assert gate_ops[0].name == 'linear'


def test_selector_any_of(tmp_path):
    ops = _trace_toy(tmp_path)
    matched = select_nodes(
        ops,
        NodeSelector.from_dict({
            'any_of': [
                {'module_type': 'MoEExpert'},
                {'module_type': 'Embedding', 'include_subclass': True},
            ]
        }),
    )
    assert len(matched) == 2


def test_selector_rejects_unknown_keys():
    with pytest.raises(ValueError, match='Unknown selector keys'):
        NodeSelector.from_dict({'module_types': 'Block'})

    with pytest.raises(ValueError, match='Unknown keys in input_param'):
        InputParamSpec.from_dict({'input': 1, 'name': 'w', 'extra': True})
