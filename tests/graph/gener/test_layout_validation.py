# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler.graph import IRGraph
from nnscaler.graph.gener.gen import IRAdapterGener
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
        # the shapes are still read at runtime, from the local shard (hidden is split in 2 along dim 1)
        assert 'nnscaler.runtime.function.full_shape(' in code
        assert 'nnscaler.runtime.function.full_size(' in code
        assert 'nnscaler.runtime.function.full_len(' in code
        assert 'scale=(1, 2)' in code


def test_dynamic_shape_reads_do_not_gather_tensor_data(tmp_path):
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.utils import mark_dynamic

    parallelize(
        _ShapeReadModel(), {'x': mark_dynamic(torch.randn(3, 4), 0)}, _shape_read_policy,
        ComputeConfig(2, 2, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    files = list(tmp_path.rglob('gencode*.py'))
    assert len(files) == 2
    for file in files:
        code = file.read_text()
        assert 'all_gather(' not in code
        assert 'allgather_' not in code


class _BatchViewModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(4, 8, bias=False)

    def forward(self, x):
        hidden = self.up(x)
        return hidden.view(hidden.size(0), -1).mean(dim=1).sum()


def test_shape_reads_are_runtime_values_without_constant_folding(tmp_path):
    # constant_folding=False keeps shape-dependent values at runtime, so the same code
    # must also work for another batch size; a trace-time constant would silently reshape wrongly
    from nnscaler.parallel import ComputeConfig, parallelize

    parallelize(
        _BatchViewModel(), {'x': torch.randn(3, 4)}, 'dp',
        ComputeConfig(1, 1, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    code = next(tmp_path.rglob('gencode0.py')).read_text()
    assert 'torch.Tensor.size(' in code
    assert 'runtime.function.identity(3)' not in code


def test_full_shape_helpers():
    from nnscaler.runtime.function import full_len, full_shape, full_size

    shard = torch.empty(3, 4)
    assert full_shape(shard, (1, 2)) == torch.Size([3, 8])
    assert full_size(shard, -1, scale=(1, 2)) == 8
    assert full_size(shard, scale=(2, 1)) == torch.Size([6, 4])
    assert full_len(shard, scale=(2, 1)) == 6


_PREFIX = 'nnscaler.customized_ops.ring_attention.maybe_shuffle.'


def _partitioned(nodes, signature, input_tensor, output_tensor):
    """Two partitioned replicas of an operator: rows 0-3 on device 0, rows 4-7 on device 1."""
    for rank in range(2):
        indices = ((rank * 4, (rank + 1) * 4), (0, 4))
        node = IRFwOperation(signature.rsplit('.', 1)[-1], signature,
                             [input_tensor.select(indices, (0, 1))], 1)
        node.set_output(0, output_tensor.select(indices, (0, 1)))
        node.device = (rank,)
        nodes.append(node)


@pytest.mark.parametrize('unshuffle', [False, True])
@pytest.mark.parametrize('pointwise', [False, True])
def test_zigzag_rows_must_be_unshuffled_before_output(unshuffle, pointwise):
    source, shuffled, restored, result = [IRFullTensor([8, 4]) for _ in range(4)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    if pointwise:
        intermediate = IRFullTensor([8, 4])
        _partitioned(nodes, 'torch.relu', shuffled, intermediate)
        shuffled = intermediate
    if unshuffle:
        _partitioned(nodes, _PREFIX + 'wrap_maybe_unshuffle', shuffled, restored)
    else:
        restored = shuffled
    consumer = IRFwOperation('linear', 'torch.nn.functional.linear', [restored.tosub()], 1)
    consumer.set_output(0, result.tosub())
    consumer.device = (0,)
    graph = IRGraph(nodes + [consumer], [source.tosub()], [result.tosub()], 'zigzag')
    if unshuffle:
        IRAdapterGener.check_zigzag_order(graph)
    else:
        with pytest.raises(ValueError, match='zigzag order'):
            IRAdapterGener.check_zigzag_order(graph)


@pytest.mark.parametrize('pointwise', [False, True])
def test_zigzag_rows_can_be_regathered_before_unshuffle(pointwise):
    # A replicated row-wise operator needs the whole (zigzag-ordered) sequence on each device.
    # The rows stay consistently permuted and are split again for wrap_maybe_unshuffle,
    # so the result is in the original order and the plan must be accepted.
    source, shuffled, gathered, restored = [IRFullTensor([8, 4]) for _ in range(4)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    if pointwise:
        intermediate = IRFullTensor([8, 4])
        _partitioned(nodes, 'torch.relu', shuffled, intermediate)
        shuffled = intermediate
    for rank in range(2):
        linear = IRFwOperation('linear', 'torch.nn.functional.linear', [shuffled.tosub()], 1)
        linear.set_output(0, gathered.tosub())
        linear.device = (rank,)
        nodes.append(linear)
    _partitioned(nodes, _PREFIX + 'wrap_maybe_unshuffle', gathered, restored)
    graph = IRGraph(nodes, [source.tosub()], [restored.tosub()], 'zigzag')
    IRAdapterGener.check_zigzag_order(graph)


def test_disabled_shuffle_does_not_reorder_rows():
    source, shuffled, result = [IRFullTensor([8, 4]) for _ in range(3)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    for node in nodes:
        node.set_kwarg('enable_ring', False)
    consumer = IRFwOperation('linear', 'torch.nn.functional.linear', [shuffled.tosub()], 1)
    consumer.set_output(0, result.tosub())
    consumer.device = (0,)
    graph = IRGraph(nodes + [consumer], [source.tosub()], [result.tosub()], 'zigzag')
    IRAdapterGener.check_zigzag_order(graph)


@pytest.mark.parametrize('unshuffle', ['replicated', 'swapped'])
def test_unshuffle_must_be_partitioned_like_the_shuffle(unshuffle):
    # A replicated unshuffle gets process_group=None and returns its input unchanged; an unshuffle
    # whose devices read other chunks than the shuffle wrote does not invert it either.
    source, shuffled, restored = [IRFullTensor([8, 4]) for _ in range(3)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    for rank in range(2):
        if unshuffle == 'replicated':
            indices = ((0, 8), (0, 4))
        else:
            indices = (((1 - rank) * 4, (2 - rank) * 4), (0, 4))
        node = IRFwOperation('wrap_maybe_unshuffle', _PREFIX + 'wrap_maybe_unshuffle',
                             [shuffled.select(indices, (0, 1))], 1)
        node.set_output(0, restored.select(indices, (0, 1)))
        node.device = (rank,)
        nodes.append(node)
    graph = IRGraph(nodes, [source.tosub()], [restored.tosub()], 'zigzag')
    with pytest.raises(ValueError, match='not partitioned like the shuffle'):
        IRAdapterGener.check_zigzag_order(graph)
