#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import torch
import torch.nn as nn
import torch.nn.functional as F

from nnscaler import mark_dynamic
from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
from nnscaler.parallel import ComputeConfig, parallelize
from nnscaler.policies import (
    OpPartition,
    complete_tensor_partitions,
    from_yaml,
    get_pas_ops,
)
from nnscaler.utils import first
from tests.utils import replace_all_device_with


class GatedFFN(nn.Module):
    def __init__(self, hidden: int = 8, inter: int = 16):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)).sum()


class ViewAttentionHead(nn.Module):
    def __init__(self, hidden: int = 8, nheads: int = 4):
        super().__init__()
        self.nheads = nheads
        self.head_dim = hidden // nheads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        b, s, _ = x.shape
        q = self.q_proj(x)
        q = q.view(b, s, self.nheads, self.head_dim)
        q = F.relu(q)
        q = q.reshape(b, s, self.nheads * self.head_dim)
        return self.o_proj(q).sum()


class ResidualBlock(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return (x + self.proj(x)).sum()


@replace_all_device_with('cpu')
def test_bidirectional_completion_megatron_ffn_single_anchor(tmp_path):
    """Specifying only down_proj row-parallel back-propagates to gate_proj & up_proj."""
    captured = {}

    spec = {
        'version': 1,
        'tensor': {
            'rules': [
                {
                    'match': {'input_param': {'input': 1, 'name': '**.down_proj.weight'}},
                    'partition': {'input': 1, 'dim': 1},
                }
            ]
        },
    }
    yaml_policy = from_yaml(spec)

    def spy_policy(graph, cfg):
        plans = yaml_policy(graph, cfg)
        for p in plans:
            if p.op.name == 'linear':
                captured[p.op.input(1).name] = p.partition
            elif p.op.name in ('silu', 'mul'):
                captured[p.op.name] = p.partition
        return plans

    parallelize(
        GatedFFN(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        spy_policy,
        ComputeConfig(2, 2),
        gen_savedir=tmp_path,
        load_module=False,
    )

    assert captured['down_proj.weight'] == OpPartition(input=1, dim=1)
    assert captured['gate_proj.weight'] == OpPartition(input=1, dim=0)
    assert captured['up_proj.weight'] == OpPartition(input=1, dim=0)
    assert captured['silu'] == OpPartition(input=0, dim=1)
    assert captured['mul'] == OpPartition(input=0, dim=1)


@replace_all_device_with('cpu')
def test_bidirectional_completion_crosses_view_and_reshape(tmp_path):
    """Anchor on o_proj row-parallel propagates backward across reshape/relu/view to q_proj."""
    inputs = {'x': torch.randn(2, 4, 8, requires_grad=True)}
    traced = to_fx_graph(ViewAttentionHead(), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    ops = get_pas_ops(graph)

    o_proj = first(op for op in ops if op.name == 'linear' and op.input(1).name.endswith('o_proj.weight'))
    q_proj = first(op for op in ops if op.name == 'linear' and op.input(1).name.endswith('q_proj.weight'))
    relu_op = first(op for op in ops if op.name == 'relu')

    res = complete_tensor_partitions(
        ops,
        tp_size=2,
        fixed_partitions={o_proj: OpPartition(input=1, dim=1)},
    )

    assert res.partitions[o_proj] == OpPartition(input=1, dim=1)
    assert res.partitions[q_proj] == OpPartition(input=1, dim=0)
    assert res.partitions[relu_op] == OpPartition(input=0, dim=2)  # head dim


@replace_all_device_with('cpu')
def test_residual_add_does_not_force_identical_input_output_layout(tmp_path):
    """Residual `x + proj(x)` shares ValueTrack id on hidden dim, but proj column-parallel stays valid."""
    spec = {
        'version': 1,
        'tensor': {
            'rules': [
                {
                    'match': {'input_param': {'input': 1, 'name': '**.proj.weight'}},
                    'partition': {'input': 1, 'dim': 0},
                }
            ]
        },
    }
    parallelize(
        ResidualBlock(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        from_yaml(spec),
        ComputeConfig(2, 2),
        gen_savedir=tmp_path,
        load_module=False,
    )


@replace_all_device_with('cpu')
def test_replica_anchor_is_locked_and_skips_dynamic_dim(tmp_path):
    inputs = {'x': mark_dynamic(torch.randn(4, 8, requires_grad=True), [0])}
    traced = to_fx_graph(GatedFFN(), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    ops = get_pas_ops(graph)

    down = first(op for op in ops if op.name == 'linear' and op.input(1).name.endswith('down_proj.weight'))
    gate = first(op for op in ops if op.name == 'linear' and op.input(1).name.endswith('gate_proj.weight'))

    # Lock gate_proj as replica while down_proj is row-parallel
    res = complete_tensor_partitions(
        ops,
        tp_size=2,
        fixed_partitions={
            down: OpPartition(input=1, dim=1),
            gate: None,
        },
        skip_dynamic_dims=True,
    )
    assert res.partitions[gate] is None
    assert res.reasons[gate] == 'anchor'
    assert res.partitions[down] == OpPartition(input=1, dim=1)
    # Dynamic batch dim 0 must not be chosen for any op
    for op, part in res.partitions.items():
        if part is not None and op.name == 'linear':
            assert not (part.input == 0 and part.dim == 0)
