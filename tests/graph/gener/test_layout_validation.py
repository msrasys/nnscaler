# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler.graph import IRGraph
from nnscaler.graph.gener.gen import _validate_zigzag_layouts
from nnscaler.ir.operator import IRDataOperation, IRFwOperation
from nnscaler.ir.tensor import IRFullTensor


class _ShapeReadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(4, 8, bias=False)
        self.down = torch.nn.Linear(8, 4, bias=False)

    def forward(self, x):
        hidden = self.up(x)
        return (self.down(hidden) * (hidden.shape[-1] + hidden.size(-1) + len(hidden))).sum()


def _shape_read_policy(graph, cfg):
    from nnscaler.policies import _replica, _tp, auto_multiref

    auto_multiref(graph)
    linears = graph.select(name='linear')
    for node in graph.select(ntype=(IRFwOperation, IRDataOperation)):
        if node.name == 'multiref':
            continue
        if node in linears:
            _tp(graph, node, [0, 1], idx=1, dim=0 if node is linears[0] else 1)
        else:
            _replica(graph, node, [0, 1])
    return graph


def test_static_shape_reads_do_not_gather_tensor_data(tmp_path):
    from nnscaler.parallel import ComputeConfig, parallelize

    parallelize(
        _ShapeReadModel(), {'x': torch.randn(3, 4)}, _shape_read_policy,
        ComputeConfig(2, 2, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    files = list(tmp_path.rglob('gencode*.py'))
    assert len(files) == 2
    for file in files:
        code = file.read_text()
        assert 'all_gather(' not in code
        assert 'allgather_' not in code


@pytest.mark.parametrize('unshuffle', [False, True])
@pytest.mark.parametrize('pointwise', [False, True])
def test_zigzag_repartition_requires_unshuffle(unshuffle, pointwise):
    source, shuffled, restored, result = [IRFullTensor([8, 4]) for _ in range(4)]
    nodes = []
    prefix = 'nnscaler.customized_ops.ring_attention.maybe_shuffle.'

    def partitioned(signature, input_tensor, output_tensor):
        for rank in range(2):
            indices = ((rank * 4, (rank + 1) * 4), (0, 4))
            node = IRFwOperation(signature.rsplit('.', 1)[-1], signature,
                                 [input_tensor.select(indices, (0, 1))], 1)
            node.set_output(0, output_tensor.select(indices, (0, 1)))
            node.device = (rank,)
            nodes.append(node)

    partitioned(prefix + 'wrap_maybe_shuffle', source, shuffled)
    if pointwise:
        intermediate = IRFullTensor([8, 4])
        partitioned('torch.relu', shuffled, intermediate)
        shuffled = intermediate
    if unshuffle:
        partitioned(prefix + 'wrap_maybe_unshuffle', shuffled, restored)
    else:
        restored = shuffled
    consumer = IRFwOperation('linear', 'torch.nn.functional.linear', [restored.tosub()], 1)
    consumer.set_output(0, result.tosub())
    consumer.device = (0,)
    graph = IRGraph(nodes + [consumer], [source.tosub()], [result.tosub()], 'zigzag')
    if unshuffle:
        _validate_zigzag_layouts(graph)
    else:
        with pytest.raises(ValueError, match='Cannot redistribute zigzag'):
            _validate_zigzag_layouts(graph)
