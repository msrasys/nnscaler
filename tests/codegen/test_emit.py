#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import torch
import pytest
import numpy as np
from nnscaler.codegen.emit import CodeEmission, IRValue
from nnscaler.ir.cten import IRCell, IRObject
from nnscaler.codegen.emit import FuncEmission
from nnscaler.graph.function import Dropout
from nnscaler.ir.operator import IRBpOperation, IRFwOperation
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.runtime.device import _group_batches
from nnscaler.ir.adapter import IRAdapter
from nnscaler.ir.adapter.prim import ChunkPrim, MovePrim, SumPrim


@pytest.mark.parametrize('signature,shape,kwargs', [
    ('torch.softmax', (2, 3), {'dim': -1}),
    ('torch.nn.functional.softmax', (2, 3), {'dim': -1}),
    ('torch.squeeze', (1, 2, 1), {}),
    ('torch.squeeze', (1, 1), {}),
    ('torch.sum', (3,), {'dim': None, 'keepdim': True}),
    ('torch.sum', (2, 3), {'dim': None, 'keepdim': True}),
    ('torch.mean', (2, 3), {'dim': None, 'keepdim': True}),
    ('torch.any', (2, 3), {'dim': None, 'keepdim': True}),
    ('torch.any', (2, 3, 4), {'dim': (-1, -2)}),
    ('torch.any', (2, 3), {}),
    ('torch.sum', (2, 3), {}),
    ('torch.mean', (2, 3), {}),
    ('torch.norm', (2, 3), {'dim': None, 'keepdim': True}),
    ('torch.norm', (2, 3, 4), {'dim': (-1, -2), 'keepdim': True}),
    ('torch.cumsum', (2, 3), {'dim': 0}),
    ('torch.sum', (2, 3, 4), {'dim': (-1, -2)}),
    ('torch.norm', (2, 3, 4), {'dim': (-1, -2)}),
    ('torch.bitwise_not', (2, 3), {}),
    ('torch.svd', (2, 3, 4), {}),
    ('torch.cumsum', (2, 3), {'dim': 0, 'dtype': torch.float64}),
])
def test_operator_call_codegen_matches_torch(signature, shape, kwargs):
    from nnscaler.graph.parser.mapping import SignFx2Op

    value = torch.randint(0, 5, shape) if signature == 'torch.bitwise_not' else torch.randn(shape)
    tensor = IRFullTensor(shape, dtype=value.dtype, requires_grad=False)
    node = SignFx2Op.map(signature)(tensor, **kwargs)
    for index, inferred_shape in node.infer_shape().items():
        node.set_output(index, IRFullTensor(inferred_shape, requires_grad=False))
    emitter = FuncEmission()
    namespace = {'torch': torch, emitter.tensor_name(node.input(0)): value}
    exec('\n'.join(emitter.emit_fnode(node, 0, 1, 1)), namespace)
    expected = eval(signature, {'torch': torch})(value, **kwargs)
    expected = expected if isinstance(expected, tuple) else (expected,)
    for output, reference in zip(node.outputs(), expected):
        torch.testing.assert_close(namespace[emitter.tensor_name(output)], reference)
        assert tuple(output.shape) == (tuple(reference.shape) or (1,))


@pytest.mark.parametrize('scalar', [np.float64(0.5), np.float32(0.25), np.int64(2), np.bool_(True)])
def test_numpy_scalar_codegen_does_not_require_numpy_alias(scalar):
    expression = CodeEmission().tensor_name({'nested': [scalar]})
    assert eval(expression, {'__builtins__': {}}) == {'nested': [scalar.item()]}


def test_tensor_name():
    repr_expr = CodeEmission().tensor_name
    assert repr_expr(1, 'model.') == '1'
    assert repr_expr('1') == "'1'"

    assert repr_expr(IRObject('name', 111, 'value'), 'model.') == 'name_111'
    assert repr_expr(IRObject('name', 111, 'value').as_attr(), 'model.') == 'model.name_111'
    assert repr_expr((IRObject('name', 111, 'value').as_attr(),), 'model.') == '(model.name_111,)'

    assert repr_expr(slice(1, None, IRObject('name', 111, 'value').as_attr()), 'model.') == 'slice(1, None, model.name_111)'
    assert repr_expr({'a': 1, 'b': IRObject('name', 111, 'value')}, 'model.') == "{'a': 1, 'b': name_111}"
    assert repr_expr([1], 'model.') == '[1]'
    assert repr_expr((1,), 'model.') == '(1,)'

    assert repr_expr((1,...), ) == '(1, Ellipsis)'

    with pytest.raises(ValueError):
        from datetime import datetime
        repr_expr(datetime.now())



def test_emit_module_attr():
    dropout = Dropout(IRFullTensor([1024, 1024], requires_grad=True), p=0.5, training=IRValue('self.training'), signature='torch.nn.functional.dropout')
    code = FuncEmission().emit_fnode(dropout, runtime_devid=0, plan_ndevs=1, runtime_ndevs=1)
    print(code)
    assert 'training=self.training' in code[0]


@pytest.mark.parametrize('unmatched_side', [None, 'input', 'output'])
def test_backward_callsite_io_tensors(unmatched_side):
    tensors = [IRFullTensor([4], name=name, requires_grad=True).tosub()
               for name in ('input', 'output1', 'output2', 'internal')]
    for tensor in tensors:
        tensor.grad = tensor.parent.grad.tosub()
    input_tensor, output1, output2, internal = tensors
    forward = IRFwOperation('test_forward', 'test_forward', [input_tensor], 2)
    forward.set_output(0, output1)
    forward.set_output(1, output2)
    input_grads = [input_tensor.grad]
    output_grads = [output2.grad, output1.grad]
    if unmatched_side == 'input':
        input_grads.append(internal.grad)
    elif unmatched_side == 'output':
        output_grads.append(internal.grad)
    backward = IRBpOperation(output_grads, input_grads)
    IRCell.make_pair(forward, backward)
    emission = FuncEmission()

    if unmatched_side is not None:
        with pytest.raises(ValueError, match='Invalid backward interface for test_forward') as exc:
            emission.get_backward_callsite_io_tensors(backward)
        assert emission.tensor_name(internal.grad) in str(exc.value)
        assert 'requires_grad' in str(exc.value)
    else:
        assert emission.get_backward_callsite_io_tensors(backward) == (
            [input_tensor], [output2, output1], output_grads, input_grads,
        )


def test_group_batches_tp_pp():
    # TP=2, PP=2, DP=4: each replica occupies four consecutive ranks.
    singletons = [[rank] for rank in range(16)]
    tp_groups = [[rank, rank + 1] for rank in range(0, 16, 2)]
    pp_groups = [[base + lane, base + lane + 2] for base in range(0, 16, 4) for lane in range(2)]
    dp_groups = [list(range(rank, 16, 4)) for rank in range(4)]
    # ZeRO-1 with zero_ngroups=2: split each DP group and reduce across matching shard owners.
    zero_subgroups = [ranks[start:start + 2] for ranks in dp_groups for start in (0, 2)]
    zero_crossgroups = [ranks[offset::2] for ranks in dp_groups for offset in range(2)]
    groups = (
        singletons + tp_groups + pp_groups + dp_groups + zero_subgroups + zero_crossgroups
        + [[1, 0], [2, 0], list(range(16))]
    )
    expected = [
        singletons,
        tp_groups,
        # P2P between matching TP lanes in adjacent pipeline stages.
        [[0, 2], [1, 3], [4, 6], [5, 7], [8, 10], [9, 11], [12, 14], [13, 15]],
        # ZeRO subgroups for optimizer-state sharding within each DP group.
        [[0, 4], [1, 5], [2, 6], [3, 7], [8, 12], [9, 13], [10, 14], [11, 15]],
        # Cross-ZeRO all-reduce between matching shard owners in the two subgroups.
        [[0, 8], [1, 9], [2, 10], [3, 11], [4, 12], [5, 13], [6, 14], [7, 15]],
        dp_groups,
    ]

    assert _group_batches(groups, 16) == expected
    assert _group_batches(groups[::-1], 16) == expected
@pytest.mark.parametrize('with_chunk', [False, True])
def test_async_receive_waits_at_first_consumer(monkeypatch, with_chunk):
    import nnscaler

    full = IRFullTensor((8,), name='received', dtype=torch.float32).tosub()
    part = full.parent.select(((0, 4),), (0, 1))
    adapter = IRAdapter([], [part if with_chunk else full])
    adapter.device = [1]
    full.cell = adapter
    adapter.prims = [
        MovePrim([], [full], shape=(8,), dtype='torch.float32', src=0, dst=1),
    ]
    if with_chunk:
        adapter.prims += [ChunkPrim([full], [part], dim=0, ranks=[1, 2])]
    pending = torch.zeros(8)
    events = []
    from nnscaler.runtime.executor import _AsyncCommHandler
    handler = _AsyncCommHandler()
    monkeypatch.setattr(nnscaler.runtime.executor, '_instance', handler)

    class Work:
        def wait(self):
            events.append('wait')
            pending.copy_(torch.arange(8, dtype=torch.float32))

    def receive(*args, **kwargs):
        assert kwargs['async_op'] is True
        events.append('receive')
        handler.submit(pending, [Work()])
        return pending

    def chunk(tensor, **kwargs):
        events.append('chunk')
        return tensor[:4]

    monkeypatch.setattr(nnscaler.runtime.adapter, 'move', receive)
    monkeypatch.setattr(nnscaler.runtime.adapter, 'chunk', chunk)
    emitter = FuncEmission()
    namespace = {'nnscaler': nnscaler, 'torch': torch}
    exec('\n'.join(emitter.emit_adapter(adapter, async_op=True)), namespace)
    result = namespace[emitter.tensor_name(adapter.output(0))]
    if with_chunk:
        assert events == ['receive', 'wait', 'chunk']
        assert torch.equal(result, torch.arange(4, dtype=torch.float32))
    else:
        # Without a local consumer the receive stays asynchronous for the
        # downstream executor to wait on.
        assert events == ['receive']
        result = handler.wait(result)
        assert events == ['receive', 'wait']
        assert torch.equal(result, torch.arange(8, dtype=torch.float32))
    handler.check_clear()


def test_async_adapter_waits_for_each_merge_input(monkeypatch):
    import nnscaler
    from nnscaler.runtime.executor import _AsyncCommHandler

    inputs = [IRFullTensor((4,), name=f'received{index}', dtype=torch.float32).tosub() for index in range(2)]
    output = IRFullTensor((4,), name='merged', dtype=torch.float32).tosub()
    adapter = IRAdapter([], [output])
    adapter.device = [2]
    for tensor in inputs + [output]:
        tensor.cell = adapter
    adapter.prims = [
        MovePrim([], [tensor], shape=(4,), dtype='torch.float32', src=index, dst=2)
        for index, tensor in enumerate(inputs)
    ] + [SumPrim(inputs, output)]
    handler = _AsyncCommHandler()
    monkeypatch.setattr(nnscaler.runtime.executor, '_instance', handler)
    events = []

    def receive(*args, src, async_op, **kwargs):
        assert async_op
        pending = torch.zeros(4)
        events.append(('receive', src))

        class Work:
            def wait(self):
                events.append(('wait', src))
                pending.copy_(torch.arange(4, dtype=torch.float32) + 10 * src)

        handler.submit(pending, [Work()])
        return pending

    monkeypatch.setattr(nnscaler.runtime.adapter, 'move', receive)
    emitter = FuncEmission()
    namespace = {'nnscaler': nnscaler, 'torch': torch}
    exec('\n'.join(emitter.emit_adapter(adapter, async_op=True)), namespace)
    assert events == [('receive', 0), ('receive', 1), ('wait', 0), ('wait', 1)]
    torch.testing.assert_close(namespace[emitter.tensor_name(output)], torch.arange(4, dtype=torch.float32) * 2 + 10)
    handler.check_clear()


@pytest.mark.parametrize('signature', ['torch.any', 'torch.sum', 'torch.mean'])
def test_full_reduction_without_keepdim_emits_plain_call(signature):
    # torch.any(x, dim=None, ...) is rejected by older PyTorch (e.g. 2.0); a full reduction
    # without keepdim must keep the plain call, and dim/keepdim only appear for keepdim=True
    from nnscaler.graph.parser.mapping import SignFx2Op

    for kwargs, spelled_out in (({}, False), ({'dim': None, 'keepdim': True}, True)):
        tensor = IRFullTensor((2, 3), dtype=torch.bool if signature == 'torch.any' else torch.float32,
                              requires_grad=False)
        node = SignFx2Op.map(signature)(tensor, **kwargs)
        for index, inferred_shape in node.infer_shape().items():
            node.set_output(index, IRFullTensor(inferred_shape, requires_grad=False))
        code = '\n'.join(FuncEmission().emit_fnode(node, 0, 1, 1))
        assert ('dim=' in code) == spelled_out
        assert ('keepdim=' in code) == spelled_out


def test_cumsum_emits_dtype_only_when_given():
    from nnscaler.graph.parser.mapping import SignFx2Op

    for kwargs in ({'dim': 0}, {'dim': 0, 'dtype': torch.float64}):
        tensor = IRFullTensor((2, 3), requires_grad=False)
        node = SignFx2Op.map('torch.cumsum')(tensor, **kwargs)
        node.set_output(0, IRFullTensor((2, 3), requires_grad=False))
        code = '\n'.join(FuncEmission().emit_fnode(node, 0, 1, 1))
        assert ('dtype=' in code) == ('dtype' in kwargs)
