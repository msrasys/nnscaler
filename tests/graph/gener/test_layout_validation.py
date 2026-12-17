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
        body = '\n'.join(line for line in code.splitlines() if not line.startswith('import '))
        assert 'all_gather(' not in body
        assert 'allgather_' not in body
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
        body = '\n'.join(line for line in code.splitlines() if not line.startswith('import '))
        assert 'all_gather(' not in body
        assert 'allgather_' not in body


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


@pytest.mark.parametrize('unshuffle', ['replicated', 'swapped', 'misaligned'])
def test_unshuffle_must_be_partitioned_like_the_shuffle(unshuffle):
    # A replicated unshuffle gets process_group=None and returns its input unchanged; an unshuffle
    # whose devices read other chunks than the shuffle wrote or straddle groups does not invert it.
    source, shuffled, restored = [IRFullTensor([8, 4]) for _ in range(3)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    for rank in range(2):
        dev = rank
        if unshuffle == 'replicated':
            indices = ((0, 8), (0, 4))
        elif unshuffle == 'swapped':
            indices = (((1 - rank) * 4, (2 - rank) * 4), (0, 4))
        else:
            indices = ((rank * 4, (rank + 1) * 4), (0, 4))
            dev = rank + 1
        node = IRFwOperation('wrap_maybe_unshuffle', _PREFIX + 'wrap_maybe_unshuffle',
                             [shuffled.select(indices, (0, 1))], 1)
        node.set_output(0, restored.select(indices, (0, 1)))
        node.device = (dev,)
        nodes.append(node)
    graph = IRGraph(nodes, [source.tosub()], [restored.tosub()], 'zigzag')
    with pytest.raises(ValueError, match='not partitioned like the shuffle'):
        IRAdapterGener.check_zigzag_order(graph)


def test_zigzag_unshuffle_across_pipeline_stages_accepted():
    # Stage 0 shuffles on aligned CP group (0, 1); Stage 1 unshuffles on aligned CP group (2, 3)
    source, shuffled, restored = [IRFullTensor([8, 4]) for _ in range(3)]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    for rank in range(2):
        indices = ((rank * 4, (rank + 1) * 4), (0, 4))
        node = IRFwOperation('wrap_maybe_unshuffle', _PREFIX + 'wrap_maybe_unshuffle',
                             [shuffled.select(indices, (0, 1))], 1)
        node.set_output(0, restored.select(indices, (0, 1)))
        node.device = (2 + rank,)
        nodes.append(node)
    graph = IRGraph(nodes, [source.tosub()], [restored.tosub()], 'zigzag')
    IRAdapterGener.check_zigzag_order(graph)


@pytest.mark.parametrize('unshuffle', [False, True])
@pytest.mark.parametrize('shuffle_target', [False, True])
def test_zigzag_scalar_loss_against_target(unshuffle, shuffle_target):
    # Even when a final .sum() reduces the sequence dimension so the module output is a scalar,
    # subtracting an unshuffled target from zigzag-ordered rows computes the wrong loss.
    from nnscaler.graph.function.function import Sub, Sum

    source, shuffled, target, diff, loss = [IRFullTensor([8, 4]) for _ in range(4)] + [IRFullTensor([1])]
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    lhs = shuffled
    if unshuffle:
        restored = IRFullTensor([8, 4])
        _partitioned(nodes, _PREFIX + 'wrap_maybe_unshuffle', shuffled, restored)
        lhs = restored
    rhs = target
    if shuffle_target:
        shuffled_target = IRFullTensor([8, 4])
        _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', target, shuffled_target)
        rhs = shuffled_target

    for rank in range(2):
        indices = ((rank * 4, (rank + 1) * 4), (0, 4))
        sub_op = Sub(lhs.select(indices, (0, 1)), rhs.select(indices, (0, 1)))
        sub_op.set_output(0, diff.select(indices, (0, 1)))
        sub_op.device = (rank,)
        sum_op = Sum(diff.select(indices, (0, 1)))
        sum_op.set_output(0, loss.select(((0, 1),), (rank, 2)))
        sum_op.device = (rank,)
        nodes.extend([sub_op, sum_op])

    graph = IRGraph(nodes, [source.tosub(), target.tosub()], [loss.tosub()], 'zigzag_loss')
    if unshuffle != shuffle_target:
        IRAdapterGener.check_zigzag_order(graph)
    else:
        with pytest.raises(ValueError, match='zigzag order'):
            IRAdapterGener.check_zigzag_order(graph)


@pytest.mark.parametrize('op_kind', ['cumsum', 'slice'])
def test_zigzag_order_sensitive_op_before_scalar_reduction_rejected(op_kind):
    from nnscaler.graph.function.function import CumSum, FullSlice, Sum

    source, shuffled = IRFullTensor([8, 4]), IRFullTensor([8, 4])
    loss = IRFullTensor([1])
    nodes = []
    _partitioned(nodes, _PREFIX + 'wrap_maybe_shuffle', source, shuffled)
    if op_kind == 'cumsum':
        seq_out = IRFullTensor([8, 4])
        seq_op = CumSum(shuffled.tosub(), dim=0)
    else:
        seq_out = IRFullTensor([4, 4])
        seq_op = FullSlice(shuffled.tosub(), slice(0, 4, 1), slice(0, 4, 1))
    seq_op.set_output(0, seq_out.tosub())
    seq_op.device = (0,)
    sum_op = Sum(seq_out.tosub())
    sum_op.set_output(0, loss.tosub())
    sum_op.device = (0,)
    graph = IRGraph(nodes + [seq_op, sum_op], [source.tosub()], [loss.tosub()], 'zigzag_seq')
    with pytest.raises(ValueError, match='zigzag order'):
        IRAdapterGener.check_zigzag_order(graph)


class _WeightShapeReadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(4, 8, bias=False)

    def forward(self, x):
        return (self.up(x) * self.up.weight.size(0)).sum()


class _RowTPShapeReadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = torch.nn.Linear(8, 4, bias=False)

    def forward(self, x):
        h = self.l0(x)
        return h.sum() / h.size(0)


class _PPStageShapeReadModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = torch.nn.Linear(4, 8, bias=False)
        self.l1 = torch.nn.Linear(8, 4, bias=False)

    def forward(self, x):
        h = self.l0(x)
        return (self.l1(h) * h.size(-1)).sum()


def test_weight_shape_read_keeps_weight_sharded(tmp_path):
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.policies import _replica, _tp, auto_multiref

    def policy(graph, cfg):
        auto_multiref(graph)
        for node in graph.select(ntype=(IRFwOperation, IRDataOperation)):
            if node.name == 'multiref':
                continue
            if node.name == 'linear':
                _tp(graph, node, [0, 1], idx=1, dim=0)
            else:
                _replica(graph, node, [0, 1])
        return graph

    parallelize(
        _WeightShapeReadModel(), {'x': torch.randn(3, 4)}, policy,
        ComputeConfig(2, 2, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    for file in tmp_path.rglob('gencode*.py'):
        code = file.read_text()
        assert 'torch.empty((4, 4)' in code
        assert 'split_allgather(up_weight' not in code
        assert 'nnscaler.runtime.function.full_size(' in code
        assert 'scale=(2, 1)' in code


def test_row_tp_partial_sum_shape_read_avoids_extra_allreduce(tmp_path):
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.policies import _replica, _tp, auto_multiref

    def policy(graph, cfg):
        auto_multiref(graph)
        for node in graph.select(ntype=(IRFwOperation, IRDataOperation)):
            if node.name == 'multiref':
                continue
            if node.name == 'linear':
                _tp(graph, node, [0, 1], idx=1, dim=1)
            else:
                _replica(graph, node, [0, 1])
        return graph

    parallelize(
        _RowTPShapeReadModel(), {'x': torch.randn(3, 8)}, policy,
        ComputeConfig(2, 2, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    for file in tmp_path.rglob('gencode*.py'):
        code = file.read_text()
        assert 'nnscaler.runtime.adapter.all_reduce(' not in code
        assert 'nnscaler.runtime.function.full_size(' in code
        assert 'scale=(1, 1)' in code


def test_pp_cross_stage_shape_read_avoids_allgather(tmp_path):
    from nnscaler.graph.schedule.predefined import PredefinedSched
    from nnscaler.graph.segment import IRSegment
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.policies import _replica, _tp, auto_multiref

    def policy(graph, cfg):
        auto_multiref(graph)
        l0, l1 = graph.select(name='linear')
        graph.staging([l0, l1])
        segs = [n for n in graph.nodes() if isinstance(n, IRSegment) and n.isfw()]
        for node in graph.select(ntype=IRDataOperation):
            _replica(graph, node, [0, 1])
        for seg, devs in zip(segs, ([0, 1], [2, 3])):
            for node in seg.nodes():
                if not isinstance(node, IRFwOperation) or node.name == 'multiref':
                    continue
                if node is l0:
                    _tp(graph, node, devs, idx=1, dim=0)
                elif node is l1 or node.name == 'identity':
                    _tp(graph, node, devs, idx=1 if node is l1 else 0, dim=1)
                else:
                    _replica(graph, node, devs)
        PredefinedSched.sched_1f1b(graph, 2, len(segs))
        return graph

    parallelize(
        _PPStageShapeReadModel(), {'x': torch.randn(4, 4)}, policy,
        ComputeConfig(4, 4, use_end2end=True, trace_strategy='cpu', constant_folding=False),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    files = sorted(tmp_path.rglob('gencode*.py'))
    assert len(files) == 4
    for file in files:
        code = file.read_text()
        body = '\n'.join(line for line in code.splitlines() if not line.startswith('import '))
        assert 'all_gather(' not in body
        assert 'allgather_' not in body
    stage1_code = next(f for f in files if f.name == 'gencode2.py').read_text()
    assert 'nnscaler.runtime.function.full_size(' in stage1_code
    assert 'scale=(1, 2)' in stage1_code


@pytest.mark.parametrize('shuffle_kv', [False, True])
def test_zigzag_allgather_cp_sharded_kv_requires_sequential_kv(shuffle_kv):
    from nnscaler.graph.function.dimops import IRDimops

    q_src, q_shuf, k_src, v_src, attn_out, restored = [
        IRFullTensor([8, 2, 4]) if i in (0, 1, 2, 3, 4) else IRFullTensor([8, 8])
        for i in range(6)
    ]
    cu = IRFullTensor([2], dtype=torch.int32)
    nodes = []
    for rank in range(2):
        idx3 = ((rank * 4, (rank + 1) * 4), (0, 2), (0, 4))
        shuf = IRFwOperation('wrap_maybe_shuffle', _PREFIX + 'wrap_maybe_shuffle',
                             [q_src.select(idx3, (0, 1))], 1)
        shuf.set_output(0, q_shuf.select(idx3, (0, 1)))
        shuf.device = (rank,)
        nodes.append(shuf)

    k_in = k_src
    if shuffle_kv:
        k_shuf = IRFullTensor([8, 2, 4])
        for rank in range(2):
            idx3 = ((rank * 4, (rank + 1) * 4), (0, 2), (0, 4))
            shuf_k = IRFwOperation('wrap_maybe_shuffle', _PREFIX + 'wrap_maybe_shuffle',
                                   [k_src.select(idx3, (0, 1))], 1)
            shuf_k.set_output(0, k_shuf.select(idx3, (0, 1)))
            shuf_k.device = (rank,)
            nodes.append(shuf_k)
        k_in = k_shuf

    zig_sig = 'nnscaler.customized_ops.ring_attention.zigzag_allgather_attn_varlen.wrap_zigzag_allgather_attn_varlen_func'
    for rank in range(2):
        idx3 = ((rank * 4, (rank + 1) * 4), (0, 2), (0, 4))
        attn = IRDimops(
            lambda *a, **k: None,
            'wrap_zigzag_allgather_attn_varlen_func',
            zig_sig,
            ['l h hd^, l h hd^, l h vd^, e^, e^, ? -> l h vd^'],
            [
                q_shuf.select(idx3, (0, 1)),
                k_in.select(idx3, (0, 1)),
                v_src.select(idx3, (0, 1)),
                cu.tosub(),
                cu.tosub(),
                None,
            ],
            cp_sharded_kv=True,
        )
        attn.set_output(0, attn_out.select(idx3, (0, 1)))
        attn.device = (rank,)
        nodes.append(attn)

    for rank in range(2):
        idx3 = ((rank * 4, (rank + 1) * 4), (0, 2), (0, 4))
        idx2 = ((rank * 4, (rank + 1) * 4), (0, 8))
        unshuf = IRFwOperation('wrap_maybe_unshuffle', _PREFIX + 'wrap_maybe_unshuffle',
                               [attn_out.select(idx3, (0, 1))], 1)
        unshuf.set_output(0, restored.select(idx2, (0, 1)))
        unshuf.device = (rank,)
        nodes.append(unshuf)

    graph = IRGraph(
        nodes,
        [q_src.tosub(), k_src.tosub(), v_src.tosub(), cu.tosub()],
        [restored.tosub()],
        'yoco_zigzag',
    )
    if shuffle_kv:
        with pytest.raises(ValueError, match='sequential row order'):
            IRAdapterGener.check_zigzag_order(graph)
    else:
        IRAdapterGener.check_zigzag_order(graph)


