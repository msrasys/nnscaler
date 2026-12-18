#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

### Only test the anno creation in these tests

from functools import reduce
from operator import add
from nnscaler.graph.function.dimops import IRDimops, OpAnno
import nnscaler.graph.function.function as F
from nnscaler.graph.parser.value_tracker import ValueTracker
from nnscaler.ir.cten import IR, IRObject, IRTensor

import pytest
import torch
import numpy as np
import math

from nnscaler.ir.tensor import IRFullTensor
from ...utils import catch_log


def o(value):
    return IRObject(value=value)


def assert_anno(op, expected):
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected


def test_handle_broadcast_multi():
    ins_anno, out_anno = F._handle_broadcast_multi([IRTensor([4]), IRTensor([3, 4]), IRTensor([2, 3, 4])])
    assert ins_anno[0] == ['c']
    assert ins_anno[1] == ['b', 'c']
    assert ins_anno[2] == ['a', 'b', 'c']
    assert out_anno == ['a', 'b', 'c']

    ins_anno, out_anno = F._handle_broadcast_multi([IRTensor([1]), IRTensor([2, 1, 4]), IRTensor([2, 3, 4])])
    assert ins_anno[0] == ['1']
    assert ins_anno[1] == ['a', '1', 'c']
    assert ins_anno[2] == ['a', 'b', 'c']
    assert out_anno == ['a', 'b', 'c']


def test_Full():
    op = F.Full([1, 2, 3], 1.)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 1 2 3'

    op = F.Full([], 1.)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 1'


def test_Randn():
    op = F.Randn(IRObject(value=[2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 2 3 4'

    for dim_track in op.output(0).dim_tracks:
        assert dim_track.deps == [op.kwargs['size'].value_track.value_id]

    op = F.Randn(2, IRObject(value=3), IRObject(value=4))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 2 3 4'

    assert op.output(0).dim_tracks[0].deps == []
    # a dim given by a size entry has exactly its length, so it shares the track
    assert op.output(0).dim_tracks[1] is op.kwargs['size'][1].value_track
    assert op.output(0).dim_tracks[2] is op.kwargs['size'][2].value_track


def test_Eye():
    op = F.Eye(IRObject(value=3))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 3^ 3^'

    op = F.Eye(IRObject(value=3), IRObject(value=4))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 3^ 4^'

    op = F.Eye(3, IRObject(value=4))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 3^ 4^'

    op = F.Eye(IRObject(value=3), 4)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 3^ 4^'


def _partition_expand(in_shape, out_shape, *size, dim):
    """Partition an expand op along input `dim` into 2 and return the sub-op size kwargs."""
    op = F.Expand(IRFullTensor(in_shape).tosub(), *size)
    op.set_output(0, IRFullTensor(out_shape).tosub())
    return [sub.kwargs['size'] for sub in op.algorithm('dim').instantiate(idx=0, dim=dim, num=2)]


def test_Expand():
    inp = IRTensor([10, 1])
    out = IRTensor([10, 2])
    op = F.Expand(inp, 10, 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ -> a 2'
    # size arguments are kept as given; only a partitioned dim is rewritten to -1
    assert op.kwargs['size'] == [10, 2]
    assert _partition_expand([10, 1], [10, 2], 10, 2, dim=0) == [[-1, 2]] * 2

    op.new([inp], [out], size=[10, 2])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ -> a 2'

    with pytest.raises(ValueError):
        F.Expand(inp, (10, 2), 1)

    with pytest.raises(ValueError):
        F.Expand(inp, 1, (10, 2))

    with pytest.raises(ValueError):
        F.Expand(inp, 1)

    with pytest.raises(ValueError):
        F.Expand(inp, (5, 2))

    op = F.Expand(inp, -1, o(1))
    assert_anno(op,  'a b^ -> a 1')
    assert op.kwargs['size'][0] == -1
    assert op.kwargs['size'][1].value == 1

    op = F.Expand(inp, -1, 1)
    assert_anno(op,  'a b^ -> a 1')
    assert op.kwargs['size'] == [-1, 1]

    assert_anno(F.Expand(inp, -1, o(2)),  'a b^ -> a 2')
    assert_anno(F.Expand(inp, o((10, 2))),  'a^ b^ -> 10 2')

    op = F.Expand(inp, o(10), o(2))
    assert_anno(op,  'a b^ -> a 2')
    assert op.kwargs['size'][0].value == 10
    assert op.kwargs['size'][1].value == 2
    for size in _partition_expand([10, 1], [10, 2], o(10), o(2), dim=0):
        assert size[0] == -1
        assert size[1].value == 2

    op = F.Expand(inp, o(10), o(-1))
    assert_anno(op,  'a b^ -> a b^')
    assert [s.value for s in op.kwargs['size']] == [10, -1]

    op = F.Expand(inp, o(10), IRObject(value=-1, is_constant=False))
    assert_anno(op,  'a b^ -> a ?')
    assert [s.value for s in op.kwargs['size']] == [10, -1]

    op = F.Expand(inp, 10, 10, 2)
    assert_anno(op, 'b c^ -> 10 b 2')
    assert op.kwargs['size'] == [10, 10, 2]
    assert _partition_expand([10, 1], [10, 10, 2], 10, 10, 2, dim=0) == [[10, -1, 2]] * 2


def test_variadic_extraction():
    def o(value):
        return IRObject(value=value)
    assert F.extract_variadic([]) == ([], [])
    assert F.extract_variadic(1) == ([1], [False])
    assert F.extract_variadic([1]) == ([1], [False])
    assert F.extract_variadic((1,)) == ([1], [False])
    assert F.extract_variadic([1, 2]) == ([1, 2], [False, False])

    assert F.extract_variadic(o([])) == ([], [])
    assert F.extract_variadic(o(1)) == ([1], [True])
    assert F.extract_variadic(o([1])) == ([1], [True])
    assert F.extract_variadic(o((1,))) == ([1], [True])
    assert F.extract_variadic(o([1, 2])) == ([1, 2], [True, True])

    assert F.extract_variadic([1, o(2)]) == ([1, 2], [False, True])
    assert F.extract_variadic([1, o(2), 3, o(4)]) == ([1, 2, 3, 4], [False, True, False, True])

    with pytest.raises(ValueError, match='.*nested.*'):
        F.extract_variadic([1, o([2, 3])])
    with pytest.raises(ValueError, match='.*nested.*'):
        F.extract_variadic([1, [2, 3]])
    with pytest.raises(ValueError, match='Unsupported type.*'):
        F.extract_variadic(True)
    with pytest.raises(ValueError, match='Unsupported type.*'):
        F.extract_variadic([1, True])
    with pytest.raises(ValueError, match='Unsupported type.*'):
        F.extract_variadic(o([1, True]))


def test_Repeat():
    inp = IRTensor([3])
    op = F.Repeat(inp, (4, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b^ -> 4 (2 b^)'

    inp = IRTensor([3])
    op = F.Repeat(inp, (4, 1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b -> 4 b'

    inp = IRTensor([3])
    op = F.Repeat(inp, 4, 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b -> 4 b'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, (4, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ -> (4 a^) (2 b^)'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, 4, 2, 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b^ c -> 4 (2 b^) c'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, (4, 2), 1)  # the args(1) is ignored
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ -> (4 a^) (2 b^)'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, (4, 1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b -> (4 a^) b'

    inp = IRTensor([3, 2])
    with pytest.raises(ValueError):
        op = F.Repeat(inp, (2))

    with pytest.raises(ValueError, match='.*nested.*'):
        op = F.Repeat(inp, 4, (4, 2))

    inp = IRTensor([3])
    op = F.Repeat(inp, o((4, 2)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b^ -> 4 (2 b^)'

    inp = IRTensor([3])
    # Constant IRObject(1) does not block partitioning; dynamic IRObject(1) does.
    op = F.Repeat(inp, (4, o(1)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b -> 4 b'

    op = F.Repeat(inp, (4, IRObject(value=1, is_constant=False)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b^ -> 4 ?'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, (4, o(2)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ -> (4 a^) (2 b^)'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, (o(4), 1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b -> (4 a^) b'

    inp = IRTensor([3, 2])
    op = F.Repeat(inp, 4, 2, o(1), 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'c d^ -> 4 2 c (2 d^)'

    inp = IRTensor([3, 2])
    with pytest.raises(ValueError):
        op = F.Repeat(inp, o(2))


def test_Topk():
    op = F.Topk(IRTensor([3, 4, 5]), 3)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 3, a b 3'
    op = F.Topk(IRTensor([3, 4, 5]), 3, dim = 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a 3 c, a 3 c'


def test_Nonzero():
    op = F.Nonzero(IRTensor([3, 4, 5]), as_tuple=True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^ -> ?, ?, ?'
    # only the number of nonzero elements is unknown
    op = F.Nonzero(IRTensor([3, 4, 5]), as_tuple=False)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^ -> ? 3'
    assert op.data_dependent_shape


def test_Where():
    op = F.Where(IRTensor([3, 4]), IRTensor([3, 4]), IRTensor([3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a b, a b -> a b'
    op = F.Where(IRTensor([3, 4]), IRTensor([4]), IRTensor([3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, b, a b -> a b'
    op = F.Where(IRTensor([3, 4]), IRTensor([1]), IRTensor([3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, 1, a b -> a b'
    op = F.Where(IRTensor([3, 4]), 1, IRTensor([3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, ?, a b -> a b'
    op = F.Where(IRTensor([3, 4]), IRTensor([3, 4]), IRTensor([4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a b, b -> a b'
    op = F.Where(IRTensor([3, 4]), IRTensor([3, 4]), IRTensor([1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a b, 1 -> a b'
    op = F.Where(IRTensor([3, 4]), IRTensor([3, 4]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a b, ? -> a b'
    op = F.Where(IRTensor([3, 4]), 1, 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, ?, ? -> a b'


def test_FullSlice():
    op = F.FullSlice(IRTensor([2, 3, 4]), None)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c, ? -> 1 a b c'

    op = F.FullSlice(IRTensor([2, 3, 4]), 1, [1.2, -1], 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, ?, ? -> 2'

    op = F.FullSlice(IRTensor([2, 3, 4]), 1, 2, 3)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, ?, ? -> 1'
    op = F.FullSlice(IRTensor([2, 3, 4]), ..., 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^, ?, ?, ? -> a b'
    op = F.FullSlice(IRTensor([2, 3, 4]), 1, 2, slice(0, 3, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, ?, ? -> 2'
    op = F.FullSlice(IRTensor([2, 3, 4]), 1, 2, slice(1, 10, 1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, ?, ? -> 3'
    op = F.FullSlice(IRTensor([2, 3, 4]), 1, None, ..., None, slice(0, 2, None))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c^, ?, ?, ?, ?, ? -> 1 b 1 2'

    with pytest.raises(RuntimeError):
        op = F.FullSlice(IRTensor([2, 3, 4]), slice(1, IRTensor([2]), 3))
    op = F.FullSlice(IRTensor([3, 4]), None, 0, slice(0, 4, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ?, ?, ? -> 1 2'
    op = F.FullSlice(IRTensor([3, 4]), [0,2], 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ?, ? -> 2'
    op = F.FullSlice(IRTensor([3, 4]), [[0,1], [1,2]], 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ?, ? -> 2 2'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b, c -> c b'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([2,2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b, c d -> c d b'
    op = F.FullSlice(IRTensor([3, 4]), [True, False, True])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ? -> ?'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([3], dtype=torch.bool), 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, c^, ? -> ?'
    op = F.FullSlice(IRTensor([3, 4]), [True, False, True], [0,1])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ?, ? -> ?'
    op = F.FullSlice(IRTensor([3, 4]), [True, False, True], IRFullTensor([2,2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, ?, c^ d^ -> ?'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([3, 4], dtype=torch.bool))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, c^ d^ -> ?'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([3]), IRFullTensor([3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, c^, d^ -> ?'
    op = F.FullSlice(IRTensor([3, 4]), IRFullTensor([2,2]), IRFullTensor([2,2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^, c^ d^, e^ f^ -> ?'


def test_GetItem():
    # obj is IRTensor, index is IRTensor
    op = F.GetItem(IRTensor([4, 2]), IRTensor([3, 5], dtype=torch.int64))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b, c d -> c d b'
    op = F.GetItem(IRTensor([4, 2]), IRTensor([3], dtype=torch.int64))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b, c -> c b'
    op = F.GetItem(IRTensor([3, 4, 2]), IRTensor([3], dtype=torch.int64))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c, d -> d b c'
    op = F.GetItem(IRTensor([3, 4, 2]), IRTensor([3, 5], dtype=torch.int64))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c, d e -> d e b c'

    # obj is IRTensor, index is not IRTensor, will call FullSlice
    op = F.GetItem(IRTensor([3, 4, 2]), 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c, ? -> b c'
    op = F.GetItem(IRTensor([3, 4, 2]), [0, 1])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c, ?, ? -> c'
    op = F.GetItem(IRTensor([3, 4, 2]), slice(0, 3, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c, ? -> 2 b c'
    op = F.GetItem(IRTensor([3, 4, 2]), [slice(None), IRTensor([3, 5], dtype=torch.int64)])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c, ?, d e -> a d e c'
    op = F.GetItem(IRTensor([3, 4, 2]), [slice(None), IRTensor([4, 2], dtype=torch.bool)])
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, d^ e^ -> a^ ?'
    # a single bool mask keeps the dims after it partitionable
    op = F.GetItem(IRTensor([3, 4, 2]), IRTensor([3, 4], dtype=torch.bool))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c, d^ e^ -> ? c'
    # obj is IRObject: the items of a dynamic object (or picked by a dynamic index) are dynamic
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=False), IRObject(value=0, is_constant=False), signature='operator.getitem')
    assert op.outputs()[0].value == 3 and op.outputs()[0].is_constant == False
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=False), IRObject(value=slice(0, 2, 1), is_constant=False), signature='operator.getitem')
    assert op.outputs()[0].value == [3, 4] and op.outputs()[0].is_constant == False
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=False), 0, signature='operator.getitem')
    assert op.outputs()[0].value == 3 and op.outputs()[0].is_constant == False
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=False), slice(0, 2, 1), signature='operator.getitem')
    assert op.outputs()[0].value == [3, 4] and op.outputs()[0].is_constant == False
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=True), 0, signature='operator.getitem')
    assert op.outputs()[0].value == 3 and op.outputs()[0].is_constant == True
    op = F.GetItem(IRObject(value=[3, 4, 5], is_constant=True), IRObject(value=0, is_constant=False), signature='operator.getitem')
    assert op.outputs()[0].value == 3 and op.outputs()[0].is_constant == False
    op = F.GetItem(IRObject(value=[IRObject(value=3), IRObject(value=4)]), IRObject(value=0, is_constant=False), signature='operator.getitem')
    assert op.outputs()[0].is_constant == False

    # obj is not a IRObject, index is a IRObject
    op = F.GetItem([1, 2, 3], IRObject(value=0, is_constant=False), signature='operator.getitem')
    assert op.outputs()[0].value == 1 and op.outputs()[0].is_constant == False

    # direct call obj[index]
    op = F.GetItem([3, 4, 2], 1)
    assert op == 4
    op = F.GetItem([3, 4, 2], slice(0, 2, 1))
    assert op == [3, 4]



def test_any_without_dim():
    # `torch.any(x, dim=None)` is rejected by older versions of torch, so no dim is given
    op = F.TorchAny(IRFullTensor((2, 4), dtype=torch.bool).tosub())
    assert op.kwargs == {}
    assert str(op.anno) == 'a^ b^ -> 1^'


def test_irobject_args_constant_folding_false():
    def T(*shape, dtype=torch.float32):
        return IRFullTensor(shape, dtype=dtype).tosub()

    def O(val):
        return IRObject(value=val, is_constant=False)

    def C(val):
        return IRObject(value=val, is_constant=True)

    # Representative ops across dim/dtype/mode/structured-arg categories,
    # with constant IRObject arguments (as given without constant folding), which keep the annotations.
    pairs = [
        (F.Softmax(T(2, 4), dim=C(-1)), F.Softmax(T(2, 4), dim=-1)),
        (F.Sum(T(2, 4), dim=C((0, 1)), keepdim=C(False)), F.Sum(T(2, 4), dim=(0, 1), keepdim=False)),
        (F.Mean(T(2, 4), dim=C(1), keepdim=C(True)), F.Mean(T(2, 4), dim=1, keepdim=True)),
        (F.Norm(T(2, 4), dim=C(1), keepdim=C(True)), F.Norm(T(2, 4), dim=1, keepdim=True)),
        (F.TorchAny(T(2, 4), dim=C(1), keepdim=C(False)), F.TorchAny(T(2, 4), dim=1, keepdim=False)),
        (F.Transpose(T(2, 4), C(0), C(1)), F.Transpose(T(2, 4), 0, 1)),
        (F.Permute(T(2, 3, 4), C((2, 0, 1))), F.Permute(T(2, 3, 4), (2, 0, 1))),
        (F.Squeeze(T(2, 1, 4), dim=C(1)), F.Squeeze(T(2, 1, 4), dim=1)),
        (F.Unsqueeze(T(2, 4), dim=C(-1)), F.Unsqueeze(T(2, 4), dim=-1)),
        (F.Cat([T(2, 4), T(2, 4)], dim=C(1)), F.Cat([T(2, 4), T(2, 4)], dim=1)),
        (F.Stack([T(2, 4), T(2, 4)], dim=C(1)), F.Stack([T(2, 4), T(2, 4)], dim=1)),
        (F.Chunk(T(2, 4), C(2), dim=C(1)), F.Chunk(T(2, 4), 2, dim=1)),
        (F.Split(T(2, 4), C(2), dim=C(1)), F.Split(T(2, 4), 2, dim=1)),
        # dynamic size arguments change output lengths (see test_value_tracker.py), so size arguments are constant here
        (F.Topk(T(2, 4), C(2), dim=C(1)), F.Topk(T(2, 4), 2, dim=1)),
        (F.Flatten(T(2, 3, 4), C(1), C(-1)), F.Flatten(T(2, 3, 4), 1, -1)),
        (F.LayerNorm(T(2, 4), C((4,)), T(4), T(4)), F.LayerNorm(T(2, 4), (4,), T(4), T(4))),
        (F.Pad(T(2, 4), C((1, 1)), mode=C('constant'), value=C(0.0)),
         F.Pad(T(2, 4), (1, 1), mode='constant', value=0.0)),
        (F.FullSlice(T(2, 4), C(0)), F.FullSlice(T(2, 4), 0)),
        (F.FullSlice(T(2, 4), C(slice(0, 2))), F.FullSlice(T(2, 4), slice(0, 2))),
        (F.Zeros(C((2, 4)), dtype=C(torch.float32)), F.Zeros((2, 4), dtype=torch.float32)),
        (F.FullLike(T(2, 4), C(1.0), dtype=C(torch.float32)), F.FullLike(T(2, 4), 1.0, dtype=torch.float32)),
        (F.Arange(C(0), C(8), C(2), dtype=C(torch.int64)), F.Arange(0, 8, 2, dtype=torch.int64)),
        (F.Div(T(2, 4), C(2.0), rounding_mode=C('floor')), F.Div(T(2, 4), 2.0, rounding_mode='floor')),
        (F.Embedding(T(2, 4, dtype=torch.long), T(10, 8), padding_idx=C(0), max_norm=C(None), norm_type=C(2.0), scale_grad_by_freq=C(False), sparse=C(False)),
         F.Embedding(T(2, 4, dtype=torch.long), T(10, 8), padding_idx=0)),
        (F.Unfold(T(1, 3, 8, 8), C(3), C(1), C(0), C(1)), F.Unfold(T(1, 3, 8, 8), 3, 1, 0, 1)),
        (F.IndexSelect(T(2, 4), C(1), T(2, dtype=torch.long)), F.IndexSelect(T(2, 4), 1, T(2, dtype=torch.long))),
        # ops whose annotations depend on the values of the arguments
        (F.Nonzero(T(2, 4), as_tuple=C(False)), F.Nonzero(T(2, 4), as_tuple=False)),
        (F.CrossEntropy(T(2, 4), T(2, dtype=torch.long), reduction=C('none')),
         F.CrossEntropy(T(2, 4), T(2, dtype=torch.long), reduction='none')),
        (F.ScaledDotProductAttention(T(1, 2, 4, 8), T(1, 2, 4, 8), T(1, 2, 4, 8), is_causal=C(False)),
         F.ScaledDotProductAttention(T(1, 2, 4, 8), T(1, 2, 4, 8), T(1, 2, 4, 8), is_causal=False)),
        (F.Flip(T(2, 4, 8), C((1, 2))), F.Flip(T(2, 4, 8), (1, 2))),
    ]
    for op_ir, op_ref in pairs:
        assert str(op_ir.anno) == str(op_ref.anno)
    # dynamic arguments: a dynamic number of chunks gives chunks of an unknown length,
    # and a dynamic is_causal can be True at runtime, which freezes the query length
    assert str(F.Chunk(T(2, 4), O(2), dim=1).anno) == 'a ?^ -> a ?^, a ?^'
    assert str(F.ScaledDotProductAttention(T(1, 2, 4, 8), T(1, 2, 4, 8), T(1, 2, 4, 8), is_causal=O(False)).anno) \
        == 'a b f^ e^, a b c^ e^, a b c^ d -> a b f^ d'
    # a dynamic reduction of a loss decides whether the batch dim is kept, so its annotation becomes ? -> ?
    loss = F.CrossEntropy(T(2, 4), T(2, dtype=torch.long), reduction=O('none'))
    assert str(loss.anno) == '?^, ?^ -> ?^'
    # shape-preserving ops with dynamic dim/dims freeze all dims instead of turning outputs into '?'
    assert str(F.Flip(T(2, 4, 8), O((1, 2))).anno) == 'a^ b^ c^ -> a^ b^ c^'
    assert str(F.Softmax(T(2, 4, 8), dim=O(-1)).anno) == 'a^ b^ c^ -> a^ b^ c^'
    assert str(F.Sort(T(2, 4, 8), dim=O(-1)).anno) == 'a^ b^ c^ -> a^ b^ c^, a^ b^ c^'
    # interpolate with a whole-container IRObject size or fractional/dynamic scale keeps N, C partitionable
    assert str(F.Interpolate(T(2, 4, 8, 8), size=O((16, 16))).anno) == 'a b 8^ 8^ -> a b ?^ ?^'
    assert str(F.Interpolate(T(2, 4, 8, 8), scale_factor=1.5).anno) == 'a b 8^ 8^ -> a b 12^ 12^'
    assert str(F.Interpolate(T(2, 4, 8, 8), scale_factor=O(2.0)).anno) == 'a b 8^ 8^ -> a b ?^ ?^'
    # a dynamic return_indices can give the indices at runtime
    assert not isinstance(F.MaxPool2d(T(1, 2, 4, 4), 2, return_indices=O(False)), IRDimops)
    # new_* keep their options, default dtype=None to input.dtype, and preserve scalar size=()
    scalar_zeros = F.NewZeros(T(2, 4), (), requires_grad=True)
    assert scalar_zeros.kwargs['size'] == () and scalar_zeros.kwargs['requires_grad'] is True
    assert str(scalar_zeros.anno) == ' -> 1^'
    assert F.NewEmpty(T(2, 4), (2, 3), pin_memory=True).kwargs['pin_memory'] is True
    new_zeros = F.NewZeros(T(2, 4, dtype=torch.float16), (2, 3))
    assert new_zeros.signature == 'nnscaler.runtime.function.zeros' and new_zeros.kwargs['dtype'] == torch.float16

    # Non-IRDimops ops with IRObject arguments.
    sz = F.Size(T(2, 4), dim=O(1), signature='torch.Tensor.size')
    assert isinstance(sz.output(0), IRObject) and sz.output(0).value == 4
    ga = F.GetAttr(IRFullTensor((2, 4)), O('shape'), signature='builtins.getattr')
    assert isinstance(ga.output(0), tuple) and len(ga.output(0)) == 2
    assert F.FInfo(O(torch.float32)) == torch.finfo(torch.float32)


def test_Max():
    op = F.Max(IRTensor([2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^ -> 1'
    op = F.Max(IRTensor([2, 3, 4]), 1, True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a 1 c, a 1 c'
    op = F.Max(IRTensor([2, 3, 4]), 1, False)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a c, a c'
    op = F.Max(IRTensor([2, 3, 4]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a c, a c'
    op = F.Max(IRTensor([2, 3, 4]), IRTensor([4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c, c -> a b c'
    op = F.Max(IRTensor([2, 3, 4]), IRObject(value=2), True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Max(IRTensor([2, 3, 4]), 2, IRObject(value=True))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Max(IRTensor([2, 3, 4]), 2, IRObject(value=False))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    op = F.Max(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=True))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Max(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=IRObject(value=True)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Max(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=None))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    op = F.Max(IRTensor([2, 3, 4]), IRObject(value=2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    # dynamic dim or keepdim replaces the annotation with ? -> ?, ?
    assert str(F.Max(IRTensor([2, 3, 4]), IRObject(value=2, is_constant=False), True).anno) == '?^ -> ?^, ?^'
    assert str(F.Max(IRTensor([2, 3, 4]), 2, IRObject(value=True, is_constant=False)).anno) == '?^ -> ?^, ?^'


def test_Squeeze():
    op = F.Squeeze(IRTensor([2, 1, 4, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c^ d -> a^ c^'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a c d'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c d -> a^ b c d'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), -1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a b c'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), -2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ d -> a b c^ d'

    op = F.Squeeze(IRTensor([2, 1, 4, 1]), (-1, -2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ d -> a b c^'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), (1, -1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a c'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), (1, -2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ d -> a c^ d'
    op = F.Squeeze(IRTensor([2, 1, 4, 1]), (0, -2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b c^ d -> a^ b c^ d'


def test_Unsqueeze():
    op = F.Unsqueeze(IRTensor([2, 4]), 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> 1 a b'
    op = F.Unsqueeze(IRTensor([2, 4]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a 1 b'
    op = F.Unsqueeze(IRTensor([2, 4]), 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a b 1'
    op = F.Unsqueeze(IRTensor([2, 4]), -3)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> 1 a b'
    op = F.Unsqueeze(IRTensor([2, 4]), -2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a 1 b'
    op = F.Unsqueeze(IRTensor([2, 4]), -1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a b 1'


def test_ScaledDotProductAttention():
    op = F.ScaledDotProductAttention(IRTensor([8, 128, 64]), IRTensor([8, 256, 64]), IRTensor([8, 256, 32]), None, 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a e d^, a b^ d^, a b^ c -> a e c'
    op = F.ScaledDotProductAttention(IRTensor([8, 128, 64]), IRTensor([8, 256, 64]), IRTensor([8, 256, 32]), None, 0.05, True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a e^ d^, a b^ d^, a b^ c -> a e^ c'
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), IRTensor([128, 256]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, f^ c^ -> a b f^ d'
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), IRTensor([1, 128, 256]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, 1 f^ c^ -> a b f^ d'
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), IRTensor([1, 8, 128, 256]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, 1 b f^ c^ -> a b f^ d'
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), IRTensor([1, 1, 256]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, 1 1 c^ -> a b f^ d'
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), IRTensor([1, 8, 128, 1]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, 1 b f^ 1 -> a b f^ d'
    # a dynamic mask dim traced as 1 may not broadcast at runtime, so the query cannot be partitioned on it
    mask = IRFullTensor([1, 8, 128, 256])
    mask.dim_tracks[0].is_constant = False
    op = F.ScaledDotProductAttention(IRTensor([16, 8, 128, 64]), IRTensor([16, 8, 256, 64]), IRTensor([16, 8, 256, 32]), mask.tosub(), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b f^ e^, a^ b c^ e^, a^ b c^ d, 1 b f^ c^ -> a^ b f^ d'
    # dynamic query / key dims traced as 1 don't share identifiers with static 1's of the mask
    query = IRFullTensor([1, 8, 128, 64])
    query.dim_tracks[0].is_constant = False
    key = IRFullTensor([1, 8, 1, 64])
    key.dim_tracks[2].is_constant = False
    op = F.ScaledDotProductAttention(query.tosub(), key.tosub(), key.tosub(), IRTensor([1, 8, 128, 1]), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b f^ e^, a b c^ e^, a b c^ d, 1 b f^ 1 -> a b f^ d'
    # a dynamic mask dim with another track may not broadcast at runtime
    op = F.ScaledDotProductAttention(query.tosub(), IRTensor([1, 8, 256, 64]), IRTensor([1, 8, 256, 32]), mask.tosub(), 0.05)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b f^ e^, a^ b c^ e^, a^ b c^ d, 1 b f^ c^ -> a^ b f^ d'


def test_MaskedFill():
    # the mask broadcasts from the trailing dims, e.g. a causal (s, s) mask on (b, h, s, s) scores
    op = F.MaskedFill(IRTensor([2, 4, 6, 6]), IRTensor([6, 6], dtype=torch.bool), 0.0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d, c d -> a b c d'
    op = F.MaskedFill(IRTensor([4, 6]), IRTensor([1, 6], dtype=torch.bool), 0.0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, 1 b -> a b'
    # a dynamic mask dim traced as 1 may not broadcast at runtime
    mask = IRFullTensor([1, 6], dtype=torch.bool)
    mask.dim_tracks[0].is_constant = False
    op = F.MaskedFill(IRTensor([4, 6]), mask.tosub(), 0.0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b, 1 b -> a^ b'


def test_reduce_dim_kwargs():
    t = IRFullTensor((2, 6, 4)).tosub()
    assert F.Sum(t, dim=1).kwargs == {'dim': 1, 'keepdim': False}
    assert F.Mean(t, dim=-1, keepdim=True).kwargs == {'dim': -1, 'keepdim': True}
    d = IRObject(value=1, is_constant=True)
    assert F.Sum(t, dim=d).kwargs['dim'].tid == d.tid
    assert F.Mean(t, dim=d).kwargs['dim'].tid == d.tid



def test_NewTensor():
    op = F.NewTensor(1)
    assert op.signature == 'nnscaler.runtime.function.tensor'
    assert repr(op.anno) == ' -> 1^'
    assert op.kwargs['data'] == 1

    op = F.NewTensor([1,2])
    assert op.signature == 'nnscaler.runtime.function.tensor'
    assert repr(op.anno) == ' -> 2^'
    assert op.kwargs['data'] == [1,2]

    op = F.NewTensor(IRObject(value=[1,2]))
    assert op.signature == 'nnscaler.runtime.function.tensor'
    assert repr(op.anno) == ' -> 2^'
    assert op.kwargs['data'].value == [1,2]

    op = F.NewTensor([1, IRObject(value=2)])
    assert op.signature == 'nnscaler.runtime.function.tensor'
    assert repr(op.anno) == ' -> 2^'
    assert op.kwargs['data'][0] == 1
    assert op.kwargs['data'][1].value == 2

    obj = IRObject(value=np.array([1,2]))
    op = F.NewTensor(obj)
    assert repr(op.anno) == ' -> 2^'
    assert op.kwargs['data'] == obj

    op = F.NewTensor(np.array([[1],[2],[3]]))
    assert repr(op.anno) == ' -> 3^ 1^'
    assert op.kwargs['data'] == [[1],[2],[3]]


def test_Setitem():
    set_val = IRObject(value=4, is_constant=False)
    # plain container with static index returns a shallow-copied plain container (no nested IRObject)
    res = F.SetItem([1, 2, 3], 0, set_val)
    assert res == [set_val, 2, 3]
    # IRObject container unwraps items to plain values (no nested IRObject) and tracks dynamic deps
    op = F.SetItem(IRObject(value=[1, 2, 3]), 0, set_val)
    assert op.outputs()[0].value == [4, 2, 3]
    assert not op.outputs()[0].is_constant
    op = F.SetItem(IRObject(value=[1, 2, 3]), 0, 4)
    assert op.outputs()[0].value == [4, 2, 3]
    assert op.outputs()[0].is_constant

    op = F.SetItem(IRObject(value=[1, 2, 3], is_constant=False), 0, set_val)
    assert op.outputs()[0].value == [4, 2, 3]
    assert not op.outputs()[0].is_constant

    # Ifexpr: tensor branch passes through, dynamic IRObject preserves track, container is unwrapped
    t_a, t_b = IRTensor([2, 4]), IRTensor([2, 4])
    if_t = F.Ifexpr(IRObject(value=True, is_constant=False), t_a, t_b).outputs()[0]
    assert isinstance(if_t, IRTensor) and if_t == t_a
    if_dyn = F.Ifexpr(IRObject(value=True, is_constant=False), set_val, 2).outputs()[0]
    assert if_dyn.value == 4 and if_dyn.value_track is set_val.value_track
    if_op = F.Ifexpr(IRObject(value=True, is_constant=False), (set_val, 2), (1, 2))
    assert if_op.outputs()[0].value == (4, 2) and if_op.outputs()[0].value_track.deps is None

    op = F.SetItem(IRTensor([3, 4, 5]), IRObject(value=slice(0, 5, 1)), IRObject(value=1.))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, ?, ? -> a^ b^ c^'

    op = F.SetItem(IRTensor([3, 4, 5]), IRTensor([3, 4, 5]), IRObject(value=1.))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, d^ e^ f^, ? -> a^ b^ c^'

    op = F.SetItem(IRTensor([3, 4, 5]), IRTensor([3]), IRObject(value=0), IRObject(value=0), IRObject(value=1.))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^, d^, ?, ?, ? -> a^ b^ c^'


def test_Len():
    op = F.Len([1, 2, 3], signature='builtins.len')
    assert op.outputs()[0].value == 3

    dyn_list = IRObject(value=[1, 2, 3], is_constant=False)
    op = F.Len(dyn_list, signature='builtins.len')
    assert op.outputs()[0].value == 3 and not op.outputs()[0].is_constant
    assert op.outputs()[0].value_track.deps == [dyn_list.value_track.value_id]

    t = IRTensor([2, 4])
    t.dim_tracks[0].is_constant = False
    shape_out = F.ShapeAsTensor(t).outputs()[0]
    assert not shape_out.is_constant and shape_out.value_track.deps == [t.dim_tracks[0].value_id]

    # Comparing a container holding a dynamic IRObject (e.g. `x.shape == (2, 4)`) unwraps and records its deps.
    dyn_dim = IRObject(value=2, is_constant=False)
    eq_out = F.CompareEQ((dyn_dim, 4), (2, 4), signature='_operator.eq').outputs()[0]
    assert eq_out.value is True and not eq_out.is_constant and eq_out.value_track.deps == [dyn_dim.value_track.value_id]
    ne_out = F.CompareNE((dyn_dim, 4), (2, 4), signature='_operator.ne').outputs()[0]
    assert ne_out.value is False and not ne_out.is_constant and ne_out.value_track.deps == [dyn_dim.value_track.value_id]


def test_Min():
    op = F.Min(IRTensor([2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^ -> 1'
    op = F.Min(IRTensor([2, 3, 4]), 1, True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a 1 c, a 1 c'
    op = F.Min(IRTensor([2, 3, 4]), 1, False)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a c, a c'
    op = F.Min(IRTensor([2, 3, 4]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a c, a c'
    op = F.Min(IRTensor([2, 3, 4]), IRTensor([4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c, c -> a b c'
    op = F.Min(IRTensor([4]), IRTensor([2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'c, a b c -> a b c'
    op = F.Min(IRTensor([2, 3, 4]), IRObject(value=2), True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Min(IRTensor([2, 3, 4]), 2, IRObject(value=True))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Min(IRTensor([2, 3, 4]), 2, IRObject(value=False))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    op = F.Min(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=True))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    op = F.Min(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=None))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    op = F.Min(IRTensor([2, 3, 4]), IRObject(value=2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b, a b'
    op = F.Min(IRTensor([2, 3, 4]), IRObject(value=2), IRObject(value=IRObject(value=True)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b 1, a b 1'
    # dynamic dim or keepdim replaces the annotation with ? -> ?, ?
    assert str(F.Min(IRTensor([2, 3, 4]), IRObject(value=2, is_constant=False), True).anno) == '?^ -> ?^, ?^'
    assert str(F.Min(IRTensor([2, 3, 4]), 2, IRObject(value=True, is_constant=False)).anno) == '?^ -> ?^, ?^'


def test_FullLike():
    op = F.FullLike(IRTensor([2, 1, 4, 1]), 1.)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a b c d'
    op_int = F.FullLike(IRTensor([3, 2]), 5)
    assert len(op_int._annos_candidates) == 1 and op_int._annos_candidates[0] == 'a b -> a b'
    op_true = F.FullLike(IRTensor([2, 2]), 1., requires_grad=True)
    assert len(op_true._annos_candidates) == 1 and op_true._annos_candidates[0] == 'a b -> a b'
    op_float = F.FullLike(IRTensor([1, 2],dtype=torch.int), 1, dtype=torch.float)
    assert len(op_float._annos_candidates) == 1 and op_float._annos_candidates[0] == 'a b -> a b'


def test_Log():
    result = F.Log(2)
    assert result == math.log(2)
    input_tensor = torch.rand(1, 2, 3)
    op = F.Log(input_tensor)
    assert torch.allclose(op, torch.log(input_tensor)) and op.shape == (1, 2, 3)
    op = F.Log(IRTensor([1,2,3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c -> a b c'
    op = F.Log(IRObject(value=6, is_constant=False), signature='math.log')
    assert op.outputs()[0].value == math.log(6) and not op.outputs()[0].is_constant


def test_ZerosLike():
    op = F.ZerosLike(IRTensor([2, 1, 4, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a b c d'
    op_true = F.ZerosLike(IRTensor([2, 2]), requires_grad=True)
    assert len(op_true._annos_candidates) == 1 and op_true._annos_candidates[0] == 'a b -> a b'
    op_float = F.ZerosLike(IRTensor([1, 2],dtype=torch.int), dtype=torch.float)
    assert len(op_float._annos_candidates) == 1 and op_float._annos_candidates[0] == 'a b -> a b'


def test_OnesLike():
    op = F.OnesLike(IRTensor([2, 1, 4, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a b c d'
    op_true = F.OnesLike(IRTensor([2, 2]), requires_grad=True)
    assert len(op_true._annos_candidates) == 1 and op_true._annos_candidates[0] == 'a b -> a b'
    op_float = F.OnesLike(IRTensor([1, 2],dtype=torch.int), dtype=torch.float)
    assert len(op_float._annos_candidates) == 1 and op_float._annos_candidates[0] == 'a b -> a b'


def test_addmm():
    op = F.Addmm(IRTensor([2, 3]), mat1=IRTensor([2, 7]), mat2=IRTensor([7, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a k^, k^ b -> a b'
    op = F.Addmm(IRTensor([1, 3]), mat1=IRTensor([2, 7]), mat2=IRTensor([7, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '1 b, a k^, k^ b -> a b'
    op = F.Addmm(IRTensor([2, 1]), mat1=IRTensor([2, 7]), mat2=IRTensor([7, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 1, a k^, k^ b -> a b'
    op = F.Addmm(IRTensor([1, 1]), mat1=IRTensor([2, 7]), mat2=IRTensor([7, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '1 1, a k^, k^ b -> a b'
    op = F.Addmm(IRTensor([3]), mat1=IRTensor([2, 3]), mat2=IRTensor([3, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b, a k^, k^ b -> a b'
    op = F.Addmm(IRTensor([7]), mat1=IRTensor([2, 3]), mat2=IRTensor([3, 7]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'b, a k^, k^ b -> a b'


def test_type():
    op = F.Type(IRTensor([2,3],dtype=None),torch.float32)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs['dtype'] == torch.float32
    op = F.Type(IRTensor([3, 5], dtype=torch.int64),torch.float32)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *'  and op.kwargs['dtype'] == torch.float32
    op = F.Type(IRTensor([3, 5], dtype=torch.int64),IRObject(value=torch.float32, is_constant=False), signature='torch.type')
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *'  and op.kwargs['dtype'].value == torch.float32
    op = F.Type(IRTensor([3, 5], dtype=torch.int64),dtype=IRObject(value=None, is_constant=False), signature='torch.type')
    assert op.outputs()[0].value == "torch.int64"
    op = F.Type(IRTensor([3, 5], dtype=torch.int64),dtype=torch.int64)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs['dtype'] == torch.int64


def test_scalar_creation():
    t = IRTensor([2, 4], dtype=torch.float16)
    for size in ((), []):
        ops = [
            F.Empty(size),
            F.Zeros(size),
            F.Ones(size),
            F.Rand(size),
            F.Randn(size),
            F.Full(size, 3.0),
            F.NewEmpty(t, size),
            F.NewZeros(t, size),
            F.NewOnes(t, size),
            F.NewFull(t, size, 3.0),
        ]
        for op in ops:
            assert op.kwargs['size'] == size
            assert str(op.anno) == ' -> 1^'
            assert len(op.output(0).dim_tracks) == 1 and op.output(0).dim_tracks[0].is_constant
            assert op.transform_space() == []

    # Dynamic empty-tuple IRObject keeps size as given and marks the scalar dim track as dependent on it.
    dyn_empty = IRObject(value=(), is_constant=False)
    op = F.Zeros(dyn_empty)
    assert op.kwargs['size'].tid == dyn_empty.tid
    assert str(op.anno) == ' -> 1^'
    assert len(op.output(0).dim_tracks) == 1
    assert op.output(0).dim_tracks[0].deps == [dyn_empty.value_track.value_id]
    op = F.Type(IRTensor([3, 5], dtype=torch.int64),"torch.int64")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs['dtype'] == 'torch.int64'
    op = F.Type(IRTensor([3, 5], dtype=torch.int64), signature='torch.type')
    assert op.outputs()[0].value == "torch.int64"


def test_to():
    with pytest.raises(ValueError, match='.*is not a valid argument.*'):
        op = F.To(IRTensor([2, 3], dtype=torch.float32), xx=None)

    with pytest.raises(ValueError, match='.*is not a valid argument.*'):
        op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, xx=None)

    with pytest.raises(ValueError, match='.*is not a valid argument.*'):
        op = F.To(IRTensor([2, 3], dtype=torch.float32), torch.float32, xx=None)

    # 1st overload
    op = F.To(IRTensor([2, 3], dtype=torch.float32))  # No arguments
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), None)  # only None
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), torch.device('cuda:0'))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), 'cuda:0')
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), device=None)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), device=torch.device('cuda:0'))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), device=0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs
    op = F.To(IRTensor([2, 3], dtype=torch.float32), device='cuda:0')
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and not op.kwargs

    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, None)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': None}

    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, None, True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': None, 'non_blocking': True}

    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, None, True, None)
    # Note type of copy is None, which is not correct.
    # because currently we don't do type checking
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': None, 'non_blocking': True, 'copy': None}

    # 1st overload with options
    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, copy=True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'copy': True}

    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, None, copy=True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': None, 'copy': True}

    op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, copy=True, non_blocking=True, memory_format=torch.contiguous_format)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'copy': True, 'non_blocking': True, 'memory_format': torch.contiguous_format}

    # 1st overload with duplicate options
    with pytest.raises(ValueError):
        op = F.To(IRTensor([2, 3], dtype=torch.float32), 0, copy=True, device=None)

    # 2nd overload
    op = F.To(IRTensor([2, 3]), torch.float32)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32}

    op = F.To(IRTensor([2, 3]), dtype=torch.float32)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32}

    op = F.To(IRTensor([2, 3]), torch.float32, False)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': torch.float32, 'non_blocking': False}

    op = F.To(IRTensor([2, 3]), torch.float32, False, copy=False, memory_format=torch.contiguous_format)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' \
        and op.kwargs == {'dtype': torch.float32, 'non_blocking': False,
                          'copy': False, 'memory_format': torch.contiguous_format}

    # duplicate options
    with pytest.raises(ValueError):
        op = F.To(IRTensor([2, 3]), torch.float32, False, non_blocking=True)

    # 3rd overload
    op = F.To(IRTensor([3, 5], dtype=torch.int64), IRTensor(dtype=torch.float32))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32}
    op = F.To(IRTensor([3, 5], dtype=torch.int64), IRTensor(dtype=torch.float32), True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32, 'non_blocking': True}
    op = F.To(IRTensor([3, 5], dtype=torch.int64), IRTensor(dtype=torch.float32), True, None)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32, 'non_blocking': True, 'copy': None}
    op = F.To(IRTensor([3, 5], dtype=torch.int64), IRTensor(dtype=torch.float32), True, copy=True)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *' and op.kwargs == {'dtype': torch.float32, 'non_blocking': True, 'copy': True}

    # duplicate options
    with pytest.raises(ValueError):
        op = F.To(IRTensor([2, 3]), IRTensor(dtype=torch.float32), False, non_blocking=True)
    # too many positional arguments
    with pytest.raises(ValueError, match='.*too many positional arguments.*'):
        op = F.To(IRTensor([3, 5], dtype=torch.int64), IRTensor(dtype=torch.float32), True, None, True)


def test_outer():
    op = F.Outer(IRTensor([2]), vec2=IRTensor([2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n, m -> n m'


def test_erf():
    op = F.Erf(IRTensor([2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a -> a'
    op = F.Erf(IRTensor([2,3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a b'
    op = F.Erf(IRTensor([2,3,4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c -> a b c'
    op = F.Erf(IRTensor([2,3,4,5]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c d -> a b c d'


def test_mul_or_multiply():
    op = F.Mul(IRTensor([1,2]),100)
    assert len(op._annos_candidates) == 2 and op._annos_candidates[0] == '*, ? -> *'
    op = F.Mul(IRTensor([1,2]),IRTensor([1,2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, a b -> a b'
    op = F.Mul(IRTensor([2,2]),IRTensor([2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b, b -> a b'
    op = F.Mul(100,IRTensor([6]))
    assert len(op._annos_candidates) == 2 and op._annos_candidates[1] == '?, * -> *'
    op = F.Mul(torch.tensor([[1, 2], [1, 2]]),100)
    assert torch.equal(torch.mul(torch.tensor([[1, 2], [1, 2]]), 100), op), "The result does not match the expected output"
    op = F.Mul(torch.tensor([[1, 2], [1, 2]]),torch.tensor([[1, 2]]))
    assert torch.equal(torch.mul(torch.tensor([[1, 2], [1, 2]]), torch.tensor([[1, 2]])), op), "The result does not match the expected output"
    op = F.Mul(torch.tensor([1, 2]),IRObject(value=100, is_constant=False), signature='torch.mul')
    assert torch.equal(op.outputs()[0].value, torch.mul(torch.tensor([1, 2]), 100)) and not op.outputs()[0].is_constant  and  torch.equal(op.outputs()[0].value, torch.tensor([100, 200]))


def test_Softmax():
    op = F.Softmax(IRTensor([2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c -> a b c'
    op = F.Softmax(IRTensor([2, 3, 4]), dim=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c -> a b^ c'
    op = F.Softmax(IRTensor([2, 3, 4]), dim=2, dtype=torch.float64)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c^ -> a b c^'
    op = F.Softmax(IRTensor([2, 3, 4]), dtype=torch.float32)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c -> a b c'


def test_Conv1D():
    op = F.Conv1D(IRTensor([3, 4]), IRTensor([3, 3, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4, oC iC+ 1 -> oC 4'
    op = F.Conv1D(IRTensor([3, 4]), IRTensor([3, 3, 1]), groups=1,padding="valid")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4, oC iC+ 1 -> oC 4'
    op = F.Conv1D(input=IRTensor([8, 32]), weight=IRTensor([16, 8, 3]), bias=IRObject(value=16),groups=1,padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC^ 32, oC iC^ 3, oC -> oC 32'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 4'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), stride=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 2'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), padding=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 6'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), padding=IRObject(value=1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 6'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), dilation=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 4'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), groups=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 4'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), groups=1,padding="valid")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, oC iC+ 1 -> n oC 4'
    op = F.Conv1D(input=IRTensor([4, 8, 32]), weight=IRTensor([16, 8, 3]), bias=IRObject(value=16),groups=1,padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC^ 32, oC iC^ 3, oC -> n oC 32'
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 1, 1]), groups=3)
    expected_annotation_for_groups = 'n (g 1) 4, (g 1) 1 1 -> n (g 1) 4'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation_for_groups
    op = F.Conv1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'n iC^ 4, oC iC^ 1, oC -> n oC 4', "Annotation mismatch."


def test_Arange():
    op = F.Arange(10)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 10^' and op.kwargs['dtype'] == torch.int64
    op = F.Arange(1, 10, 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 5^' and op.kwargs['dtype'] == torch.int64
    op = F.Arange(1, 10, 2, dtype=torch.float)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 5^' and op.kwargs['dtype'] == torch.float
    op = F.Arange(1.0, 10.0, 2.0)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 5^' and op.kwargs['dtype'] == torch.float
    op = F.Arange(IRObject(value=10))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 10^' and op.kwargs['dtype'] == torch.int64
    op = F.Arange(IRObject(value=1), IRObject(value=10.0), 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == ' -> 5^' and op.kwargs['dtype'] == torch.float


def test_Flatten():
    op = F.Flatten(IRTensor([2,3,4,5]), 1, 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c^ d -> a (b^ c^) d'
    op = F.Flatten(IRTensor([2,3,4,5]), 1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b^ c^ d^ -> a (b^ c^ d^)'
    op = F.Flatten(IRTensor([2,3,4,5]), end_dim = 2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a^ b^ c^ d -> (a^ b^ c^) d'


def test_Gather():
    op = F.Gather(IRTensor([2, 5, 3]), 2, IRTensor([2, 5, 1]))
    expected_annotation = 'a b c^, ?, a b f^ -> a b f^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 5, 3]), 2, IRTensor([2, 5, 3]))
    expected_annotation = 'a b c^, ?, a b c^ -> a b c^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 5, 3]), 2, IRTensor([2, 4, 3]))
    expected_annotation = 'a b^ c^, ?, a e^ c^ -> a e^ c^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 5, 3]), 2, IRTensor([1, 3, 1]))
    expected_annotation = 'a^ b^ c^, ?, d^ e^ f^ -> d^ e^ f^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 5, 3]), 1, IRTensor([2, 2, 3]))
    expected_annotation = 'a b^ c, ?, a e^ c -> a e^ c'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 5, 3]), 0, IRTensor([1, 5, 3]))
    expected_annotation = 'a^ b c, ?, d^ b c -> d^ b c'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 3]), 1, IRTensor([2, 1]))
    expected_annotation = 'a b^, ?, a d^ -> a d^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 3]), 1, IRTensor([1, 1]))
    expected_annotation = 'a^ b^, ?, c^ d^ -> c^ d^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."
    op = F.Gather(IRTensor([2, 3]), -1, IRTensor([1, 1]))
    expected_annotation = 'a^ b^, ?, c^ d^ -> c^ d^'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Gather."


def test_Ceil():
    input_tensor = IRTensor([2, 3])
    op = F.Ceil(input_tensor)
    expected_annotation = '* -> *'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Ceil."
    input_tensor = IRTensor([2, 3, 4])
    op = F.Ceil(input_tensor)
    expected_annotation = '* -> *'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Ceil."


def test_Sign():
    input_tensor = IRTensor([2, 3])
    op = F.Sign(input_tensor)
    expected_annotation = '* -> *'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Sign."
    input_tensor = IRTensor([2, 3, 4])
    op = F.Sign(input_tensor)
    expected_annotation = '* -> *'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Sign."


def test_Unfold():
    input_tensor = IRTensor([2, 3, 32, 32])
    kernel_size = (3, 3)
    stride = (2, 2)
    padding = (1, 1)
    dilation = (1, 1)
    op = F.Unfold(input_tensor, kernel_size=kernel_size, dilation=dilation, padding=padding, stride=stride)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'N C 32 32 -> N (C 9) 256'


def test_Sigmoid():
    op = F.Sigmoid(IRTensor([2, 3, 4]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '* -> *'


def test_BitwiseOr():
    op = F.BitwiseOr(IRTensor([8, 10]), IRTensor([10]))
    assert op._annos_candidates[0] == 'a b, b -> a b'


def test_TorchAny():
    op = F.TorchAny(IRTensor([10, 10]))
    assert op._annos_candidates[0] == 'a^ b^ -> 1'

    op = F.TorchAny(IRTensor([10, 10]), dim=1)
    assert op._annos_candidates[0] == 'a^ b^ -> a^'

    op = F.TorchAny(IRTensor([10, 10]), dim=1, keepdim=True)
    assert op._annos_candidates[0] == 'a^ b^ -> a^ 1'


def test_L1Loss():
    op = F.L1Loss(IRTensor([8, 10]), IRTensor([8, 10]), reduction='sum')
    assert op._annos_candidates[0] == 'a+ b+, a+ b+ -> 1'

    op = F.L1Loss(IRTensor([8, 10]), IRTensor([8, 10]), reduction='mean')
    assert op._annos_candidates[0] == 'a^ b^, a^ b^ -> 1'


def test_SVD():
    op = F.SVD(IRTensor([3, 4]))
    assert op._annos_candidates[0] == 'a^ b^ -> a^ a^, a^, b^ a^'

    op = F.SVD(IRTensor([4, 3]))
    assert op._annos_candidates[0] == 'a^ b^ -> a^ b^, b^, b^ b^'

    op = F.SVD(IRTensor([4, 3]), False)
    assert op._annos_candidates[0] == 'a^ b^ -> a^ a^, b^, b^ b^'


def test_Diag():
    op = F.Diag(IRTensor([5, 10]), 0)
    assert op._annos_candidates[0] == '5 10 -> 5'

    op = F.Diag(IRTensor([5, 10]), 5)
    assert op._annos_candidates[0] == '5 10 -> 5'

    op = F.Diag(IRTensor([5, 10]), 7)
    assert op._annos_candidates[0] == '5 10 -> 3'

    op = F.Diag(IRTensor([5, 10]), 10)
    assert op._annos_candidates[0] == '5 10 -> 0'

    op = F.Diag(IRTensor([5, 10]), -1)
    assert op._annos_candidates[0] == '5 10 -> 4'


def test_Conv2D():
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 4 4'
    op = F.Conv2D(IRTensor([3, 4, 4]), IRTensor([3, 3, 1, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4 4, oC iC+ 1 1 -> oC 4 4'
    op = F.Conv2D(IRTensor([3, 4, 4]), IRTensor([3, 3, 1, 1]), groups=1, padding="valid")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4 4, oC iC+ 1 1 -> oC 4 4'
    op = F.Conv2D(input=IRTensor([8, 32, 32]), weight=IRTensor([16, 8, 3, 3]), bias=IRObject(value=16), groups=1, padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC^ 32 32, oC iC^ 3 3, oC -> oC 32 32'
    op = F.Conv2D(input=IRTensor([8, 32, 32]), weight=IRTensor([16, 4, 3, 3]), bias=IRObject(value=16), groups=2, padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '(g 4) 32 32, (g 8) 4 3 3, (g 8) -> (g 8) 32 32'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), stride=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 2 2'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), padding=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 6 6'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), padding=IRObject(value=1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 6 6'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), dilation=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 4 4'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), groups=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 4 4'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), groups=1, padding="valid")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, oC iC+ 1 1 -> n oC 4 4'
    op = F.Conv2D(input=IRTensor([4, 8, 32, 32]), weight=IRTensor([16, 8, 3, 3]), bias=IRObject(value=16), groups=1, padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC^ 32 32, oC iC^ 3 3, oC -> n oC 32 32'
    op = F.Conv2D(input=IRTensor([4, 8, 32, 32]), weight=IRTensor([16, 4, 3, 3]), bias=IRObject(value=16), groups=2, padding="same")
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n (g 4) 32 32, (g 8) 4 3 3, (g 8) -> n (g 8) 32 32'
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 1, 1, 1]), groups=3)
    expected_annotation_for_groups = 'n (g 1) 4 4, (g 1) 1 1 1 -> n (g 1) 4 4'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation_for_groups
    op = F.Conv2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'n iC^ 4 4, oC iC^ 1 1, oC -> n oC 4 4', "Annotation mismatch."


def test_ConvTranspose2D():
    op = F.ConvTranspose2D(IRTensor([3, 4, 4]), IRTensor([3, 3, 1, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4 4, iC+ oC 1 1 -> oC 4 4'
    op = F.ConvTranspose2D(IRTensor([3, 4, 4]), IRTensor([3, 3, 1, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'iC+ 4 4, iC+ oC 1 1, oC -> oC 4 4', "Annotation mismatch."
    op = F.ConvTranspose2D(IRTensor([3, 4, 4]), IRTensor([3, 3, 1, 1]), padding=IRObject(value=1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4 4, iC+ oC 1 1 -> oC 2 2'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 4 4'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), stride=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 7 7'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), padding=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 2 2'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), padding=IRObject(value=1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 2 2'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), dilation=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 4 4'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), groups=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1 -> n oC 4 4'
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 1, 1, 1]), groups=3)
    expected_annotation_for_groups = 'n (groups group_size^) 4 4, (groups group_size^) oC 1 1 -> n (groups oC) 4 4'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation_for_groups
    op = F.ConvTranspose2D(IRTensor([2, 3, 4, 4]), IRTensor([3, 3, 1, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'n iC+ 4 4, iC+ oC 1 1, oC -> n oC 4 4', "Annotation mismatch."


def test_ConvTranspose1D():
    op = F.ConvTranspose1D(IRTensor([3, 4]), IRTensor([3, 3, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'iC+ 4, iC+ oC 1 -> oC 4'
    op = F.ConvTranspose1D(IRTensor([3, 4]), IRTensor([3, 3, 1]), groups=3)
    expected_annotation_for_groups = '(groups group_size^) 4, (groups group_size^) oC 1 -> (groups oC) 4'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation_for_groups
    op = F.ConvTranspose1D(IRTensor([3, 4]), IRTensor([3, 3, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'iC+ 4, iC+ oC 1, oC -> oC 4', "Annotation mismatch."
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 4'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), stride=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 7'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), padding=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 2'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), padding=IRObject(value=1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 2'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), dilation=2)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 4'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), groups=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1 -> n oC 4'
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), groups=3)
    expected_annotation_for_groups = 'n (groups group_size^) 4, (groups group_size^) oC 1 -> n (groups oC) 4'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation_for_groups
    op = F.ConvTranspose1D(IRTensor([2, 3, 4]), IRTensor([3, 3, 1]), bias=IRObject(value=3))
    assert op._annos_candidates[0] == 'n iC+ 4, iC+ oC 1, oC -> n oC 4', "Annotation mismatch."


def test_Pad():
    op = F.Pad(IRTensor([3, 3, 4, 2]), pad=(1, 1))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c 2 -> a b c 4'
    op = F.Pad(IRTensor([3, 3, 4, 2]), pad=(1, 1, 2, 2))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b 4 2 -> a b 8 4'
    op = F.Pad(IRTensor([3, 3, 4, 2]), pad=(0, 1, 2, 1, 3, 3))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 3 4 2 -> a 9 7 3'
    op = F.Pad(IRTensor([3, 4, 2]), pad=(0, 1, 2, 1, 3, 3))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '3 4 2 -> 9 7 3'
    op = F.Pad(IRTensor([3, 3, 4, 2]), pad=(o(1), o(1)))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b c 2 -> a b c 4'


def test_Split():
    op = F.Split(IRTensor([3, 3, 4, 2]), split_size_or_sections=1)
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '3 b c d -> 1 b c d, 1 b c d, 1 b c d'
    # a dynamic split size or sections give dynamic output lengths
    op = F.Split(IRTensor([5, 3, 4, 2]), split_size_or_sections=IRObject(value=2, is_constant=False))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '5 b c d -> ? b c d, ? b c d, ? b c d'
    op = F.Split(IRTensor([7, 3, 4, 2]), split_size_or_sections=IRObject(value=[2, 2, 3], is_constant=False))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '7 b c d -> ? b c d, ? b c d, ? b c d'
    op = F.Split(IRTensor([7, 3, 4, 2]), split_size_or_sections=IRObject(value=[2, 2, 3], is_constant=True))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '7 b c d -> 2 b c d, 2 b c d, 3 b c d'

    # On a dynamic dim, a constant split size can change the number of outputs at runtime,
    # which is warned (also for a dim marked dynamic), with the traced number of outputs.
    dyn = IRFullTensor([6, 4])
    dyn.dim_tracks[0].is_constant = False
    dyn.dim_tracks[0].is_dynamic_input = True
    with catch_log(F._logger) as log_stream:
        op = F.Split(dyn, split_size_or_sections=2)
    assert len(op.outputs()) == 3
    assert 'has the traced number of outputs' in log_stream.getvalue()
    # A dynamic split size is allowed.
    op = F.Split(dyn, split_size_or_sections=IRObject(value=3, is_constant=False))
    assert len(op.outputs()) == 2


def test_view_partition_whole_dynamic_size():
    full_x = IRFullTensor((2, 6))
    full_x.dim_tracks[0].is_constant = False
    full_x.dim_tracks[1].is_constant = False
    size = IRObject(value=[2, 6], is_constant=False)
    op = F.View(full_x.tosub(), size)
    op.set_output(0, IRFullTensor((2, 6)).tosub())
    # The entries of a single dynamic size object cannot be rewritten,
    # so the dims are frozen instead of baking the trace-time sizes into the sub-ops.
    # Its int entries are not related to the input dims.
    assert str(op.anno) == '?^ ?^ -> ?^ ?^'
    assert not op.algorithm('dim').satisfy(idx=0, dim=1, num=2)


def test_ViewAsComplex():
    op = F.ViewAsComplex(IRTensor([2, 3, 2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b 2 -> a b'
    op = F.ViewAsComplex(IRTensor([2]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '2 -> 1'


def test_ViewAsReal():
    op = F.ViewAsReal(IRTensor([2, 3]))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b -> a b 2'
    op = F.ViewAsReal(IRTensor(shape=None))
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == '1 -> 2'


def factors(n):
    return set(reduce(
        list.__add__,
        ([i, n//i] for i in range(1, int(n**0.5) + 1) if n % i == 0)))


def verify_partition(op: IRDimops):
    anno = op.anno
    inputs = torch.randn(op.inputs()[0].shape)
    outputs = inputs.reshape(**IR.try_unwrap(op.kwargs)).clone() \
        if 'reshape' in op.signature \
        else inputs.view(**IR.try_unwrap(op.kwargs)).clone()

    def _get_anno_ids_map(shape_annos: tuple):
        anno_ids = {}
        for idx, shape in enumerate(shape_annos):
            for eidx, edim in enumerate(shape.dims):
                for identifier in edim.identifiers:
                    if identifier[0].isalpha():
                        anno_ids[(idx, eidx)] = identifier
                        break
        return anno_ids

    # (input_idx, input_dim) -> identifier
    input_anno_ids = _get_anno_ids_map(anno.inputs())
    output_anno_ids = _get_anno_ids_map(anno.outputs())
    # assume each identifier is unique, which is true for reshape/view
    # identifier -> (input_idx, input_dim)
    reverse_input_anno_ids = {v: k for k, v in input_anno_ids.items()}
    reverse_output_anno_ids = {v: k for k, v in output_anno_ids.items()}

    transforms = anno.transform_space()
    transform_rules = {}
    for transform_rule in op.transform_rules:
        transform_rules[
            (transform_rule.inputs()[0].dims[0], transform_rule.outputs()[0].dims[0])
        ] = transform_rule.modifier()

    for transform in transforms:
        input_idx, input_dim = transform
        identifier = input_anno_ids[transform]
        output_idx, output_dim = reverse_output_anno_ids[identifier]

        # only one input/one output for reshape/view
        assert input_idx == 0
        assert output_idx == 0

        dim_size = anno.getlen(identifier)
        for factor in factors(dim_size):
            # simulate the partition process
            # 1. chunk input tensor
            input_chunks = torch.chunk(inputs, factor, dim=input_dim)
            # 2. update kwargs
            kwargs = transform_rules[(input_dim, output_dim)](op.kwargs, 0, input_dim, factor, 0)
            kwargs = IR.try_unwrap(kwargs)
            # 3. reshape/view
            reshaped_input_chunks = [chunk.reshape(**kwargs) for chunk in input_chunks] \
                if 'reshape' in op.signature \
                else [chunk.view(**kwargs) for chunk in input_chunks]
            # 4. compare with actual output
            output_chunks = torch.chunk(outputs, factor, dim=output_dim)
            for i in range(factor):
                assert torch.equal(reshaped_input_chunks[i], output_chunks[i])


def test_reshape_view():
    RVF = {F.Reshape: 'shape', F.View: 'size'}
    for f, kwname in RVF.items():
        query = IRTensor([2048, 1, 2, 512])
        op = f(query, IRObject(value=2048), IRObject(value=1), -1, 32)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 1 b 512 -> a 1 (b 16) 32'
        assert IR.try_unwrap(op.kwargs[kwname]) == (2048, 1, -1, 32)
        assert [type(x) for x in op.kwargs[kwname]] == [IRObject, IRObject, int, int]
        verify_partition(op)

        query = IRTensor([10, 12, 16, 18])
        op = f(query, 10, 2, 3, 32, 18)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a (b 6) 16 c -> a b 3 32 c'
        verify_partition(op)

        query = IRTensor([2, 16, 32, 32])
        op = f(query, 1, 32, 32, 32)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 16 b c -> 1 (a 16) b c'
        verify_partition(op)

        query = IRTensor([10, 12, 16, 18])
        op = f(query, 10, 24, 8, 18)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a b 16 c -> a (b 2) 8 c'
        verify_partition(op)

        query = IRTensor([10, 12, 16, 18])
        op = f(query, 10, 16, 12, 18)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 12 16 b -> a 16 12 b'
        verify_partition(op)

        query = IRTensor([2, 1, 1, 16, 32, 1, 1, 32])
        op = f(query, 1, 32, 32, 1, 32)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 1 1 16 b 1 1 c -> 1 (a 16) b 1 c'
        verify_partition(op)

        query = IRTensor([10, 1, 1, 5, 1, 7, 1, 1])
        op = f(query, 10, 5, 7, 1)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 1 1 b 1 c 1 1 -> a b c 1'
        verify_partition(op)

        query = IRTensor([10, 1, 1, 5, 1, 7, 1, 1])
        op = f(query, 10, 5, 7)
        assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == 'a 1 1 b 1 c 1 1 -> a b c'
        verify_partition(op)


def test_make_collection():
    # test non-irobject
    l = [1, 2, 3]
    t = (1, 2, 3)
    s = slice(*l)
    r = F.MakeList(l)
    assert r == l
    r = F.MakeTuple(t)
    assert r == t
    r = F.MakeSlice(*l)
    assert r == s

    # test irobject items
    l = [IRObject(value=1), IRFullTensor([2]), 3]
    t = (IRObject(value=1), IRFullTensor([2]), 3)
    s = slice(*l)
    r = F.MakeList(l)
    assert r == l
    r = F.MakeTuple(t)
    assert r == t
    r = F.MakeSlice(*l)
    assert r == s

    # test whole irobject
    l = IRObject(value=[1, 2, 3])
    t = IRObject(value=(1, 2, 3))
    r = F.MakeList(l, signature='builtins.list')
    assert r.output(0).value == l.value
    r = F.MakeTuple(t, signature='builtins.tuple')
    assert r.output(0).value == t.value
    # MakeSlice is not valid.
    # F.MakeSlice(s)


def test_dict_update_invalidates_constant_entry_tracks():
    default = IRObject(value=2, is_constant=True)
    source = IRObject(value={'other': 3}, is_constant=False)
    updated = F.DictUpdate({'scale': default}, source).output(0)
    scale = F.GetItem(updated, 'scale', signature='operator.getitem').output(0)
    assert default.is_constant and not scale.is_constant
    assert source.value_track.value_id in updated.value_track.deps
    assert updated.value_track.value_id in scale.value_track.deps


def test_dict_keys_values_items():
    # normal dict
    d = {'a': 1, 'b': 2, 'c': 3}
    r = F.DictKeys(d)
    assert r.output(0).value == tuple(d.keys())
    r = F.DictValues(d)
    assert r.output(0).value == tuple(d.values())
    r = F.DictItems(d)
    assert r.output(0).value == tuple(d.items())

    d = {'a': IRFullTensor([1]), 'b': IRFullTensor([2]), 'c': IRFullTensor([3])}
    r = F.DictKeys(d)
    assert r.output(0).value == tuple(d.keys())
    r = F.DictValues(d)
    # IRFullTensor will be reconstructed, so their ids are different
    assert all(x.shape == y.shape and x != y for x, y in zip(r.output(0), d.values()))
    r = F.DictItems(d)
    # key will never be wrapped with IRObject
    # IRFullTensor will be reconstructed, so their ids are different
    assert all(x[0] == y[0] and x[1].shape == y[1].shape and x[1] != y[1] for x, y in zip(r.output(0), d.items()))

def test_Stack():
    op = F.Stack([IRTensor([2, 3]), IRTensor([2, 3]), IRTensor([2, 3])], dim=0)
    expected_annotation = 'a b, a b, a b -> 3 a b'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Stack."
    op = F.Stack([IRTensor([2, 3]), IRTensor([2, 3]), IRTensor([2, 3])], dim=1)
    expected_annotation = 'a b, a b, a b -> a 3 b'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Stack."
    op = F.Stack([IRTensor([2, 3]), IRTensor([2, 3]), IRTensor([2, 3])], dim=2)
    expected_annotation = 'a b, a b, a b -> a b 3'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Stack."

    op = F.Stack([IRTensor([]), IRTensor([]), IRTensor([])], dim=0)
    expected_annotation = '1, 1, 1 -> 3'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Stack."


def test_Dot():
    op = F.Dot(IRTensor([4]), IRTensor([4]))
    expected_annotation = 'k+, k+ -> 1'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation, "Annotation mismatch for Dot."


def test_chunk():
    op = F.Chunk(IRTensor([8, 10]), chunks=4, dim=0)
    expected_annotation = '8 b -> 2 b, 2 b, 2 b, 2 b'
    assert len(op._annos_candidates) == 1 and op._annos_candidates[0] == expected_annotation
    value_tracker = ValueTracker()
    value_tracker.track_nodes([op])
    value_tracker.complete_tracking([op])
    input_dim_tracks = op.input(0).dim_tracks
    output_dim_tracks = [out.dim_tracks for out in op.outputs()]
    # all dim 1 tracks should be the same
    assert output_dim_tracks[0][1] is input_dim_tracks[1]
    # output dim 0 tracks should depend on input dim 0 track
    assert output_dim_tracks[0][0].deps == [input_dim_tracks[0].value_id]
    for output_dim_track in output_dim_tracks[1:]:
        assert output_dim_track[0] is output_dim_tracks[0][0]
        assert output_dim_track[1] is output_dim_tracks[0][1]
    assert True


def test_select_scatter_dynamic_dim():
    # value tracking works on full tensors, the same as in the parser
    x = IRFullTensor((2, 6, 4))
    x.dim_tracks[1].is_constant = False
    x.dim_tracks[1].with_no_dep()
    src = IRFullTensor((2, 4))
    op = F.SelectScatter(x, src, 1, 0)
    # the scattered dim is frozen, but keeps an identifier shared with the output
    assert str(op.anno) == 'a b^ c, a c -> a b^ c'
    op.set_output(0, IRFullTensor((2, 6, 4)))
    tracker = ValueTracker()
    tracker.track_values([x, src])
    tracker.track_nodes([op])
    # the output dim is the (dynamic) input dim
    assert op.output(0).dim_tracks[1] is x.dim_tracks[1]
    assert not op.output(0).dim_tracks[1].is_constant


def test_ExpandAs():
    def T(shape, dynamic_dims=()):
        t = IRFullTensor(shape)
        for d in dynamic_dims:
            t.dim_tracks[d].is_constant = False
        return t.tosub()

    # static 1's broadcast, the other dims share identifiers with `other`
    op = F.ExpandAs(T((1, 6, 1)), T((2, 6, 4)))
    assert str(op.anno) == '1^ b 1^, a b c -> a b c'
    # leading dims only come from `other`
    op = F.ExpandAs(T((4,)), T((2, 6, 4)))
    assert str(op.anno) == 'c, a b c -> a b c'
    # a dynamic dim traced as 1 may not broadcast at runtime, so the dim of `other` is frozen
    op = F.ExpandAs(T((1, 4), dynamic_dims=[0]), T((6, 4), dynamic_dims=[0]))
    assert str(op.anno) == '1^ b, a^ b -> a^ b'
    with pytest.raises(ValueError):
        F.ExpandAs(T((3, 4)), T((6, 4)))


def test_broadcast_dynamic_dim_traced_as_one():
    x = IRFullTensor((1, 8))
    x.dim_tracks[0].is_constant = False
    y = IRFullTensor((4, 8))
    # x's dim 0 may not broadcast at runtime, so y cannot be partitioned on it
    assert str(F.Add(x.tosub(), y.tosub()).anno) == '1^ b, a^ b -> a^ b'
    # a static 1 broadcasts as usual
    assert str(F.Add(IRFullTensor((1, 8)).tosub(), y.tosub()).anno) == '1^ b, a b -> a b'

    # all traced as 1: a static 1 broadcasts to a dynamic one, which gives the output dim
    static_one = IRFullTensor((1, 8))
    assert str(F.Add(x.tosub(), static_one.tosub()).anno) == 'a b, 1^ b -> a b'
    assert str(F.Add(static_one.tosub(), IRFullTensor((1, 8)).tosub()).anno) == 'a b, a b -> a b'
    # with several dynamic ones, any of them may broadcast, so the output length is unknown
    x2 = IRFullTensor((1, 8))
    x2.dim_tracks[0].is_constant = False
    assert str(F.Add(x.tosub(), x2.tosub()).anno) == '1^ b, 1^ b -> ?^ b'
    # but inputs with the same track have the same length
    x3 = IRFullTensor((1, 8))
    x3.dim_tracks = x.dim_tracks
    assert str(F.Add(x.tosub(), x3.tosub()).anno) == 'a b, a b -> a b'


def test_fullslice_dynamic_slice_object():
    # a dynamic slice object is not a full slice, even if its traced value is
    s = IRObject(value=slice(None, None, None), is_constant=False)
    op = F.FullSlice(IRFullTensor((4, 8)).tosub(), s)
    assert str(op.anno) == 'a^ b, ?^ -> ?^ b'


def test_squeeze_dim_with_irobject():
    d = IRObject(value=1, is_constant=True)
    op = F.Squeeze(IRFullTensor((2, 1, 4)).tosub(), dim=(d,))
    # the dim containing a (constant) IRObject is kept as given
    kept = op.kwargs['dim'][0]
    assert isinstance(kept, IRObject) and kept.tid == d.tid


def test_new_registered_ops():
    x = IRFullTensor((4, 8, 6, 6)).tosub()
    y = IRFullTensor((4, 8, 10)).tosub()
    c = IRFullTensor((8,)).tosub()
    # statistics over the groups and spatial dims, the batch, or the spatial dims
    assert str(F.CubeGroupNorm(x, c, c, num_groups=2).anno) == 'a b^ c^ d^, b^, b^ -> a b^ c^ d^'
    assert str(F.BatchNorm(y, c, c, c, c).anno) == 'a^ b c^, b, b, b, b -> a^ b c^'
    assert str(F.InstanceNorm(x).anno) == 'a b c^ d^ -> a b c^ d^'
    # reductions that cannot be summed
    assert str(F.AMax(x, 1, keepdim=True).anno) == 'a b^ c d -> a 1^ c d'
    assert str(F.LogSumExp(x, (2, 3)).anno) == 'a b c^ d^ -> a b'
    assert str(F.MaxPool2d(x, 2).anno) == 'a b 6^ 6^ -> a b 3^ 3^'
    assert str(F.Interpolate(x, scale_factor=2).anno) == 'a b 6^ 6^ -> a b 12^ 12^'
    # the dims are given to torch.flip as a tuple, whatever the call is
    assert F.Flip(x, 0, 1).kwargs['dims'] == (0, 1)
    assert F.Flip(x, 1).kwargs['dims'] == (1,)
    assert F.Flip(x, [0, -1]).kwargs['dims'] == (0, -1)
    # a single output is kept as an unregistered op
    assert not isinstance(F.Unbind(IRFullTensor((1, 4)).tosub(), 0), IRDimops)


def test_sym_op_folding():
    from nnscaler.ir.cten import SymExpr
    s = '#1'
    assert SymExpr.op('add', SymExpr.op('sub', s, 1), 1) == s
    assert SymExpr.op('floordiv', SymExpr.op('floordiv', s, 2), 3) == ('floordiv', s, 6)
    # (s // -2) // -3 is not s // 6
    assert SymExpr.op('floordiv', SymExpr.op('floordiv', s, -2), -3) == ('floordiv', ('floordiv', s, -2), -3)


def test_new_tensor_of_dynamic_scalar():
    n = IRObject(value=3, is_constant=False)
    # a scalar always gives the same shape
    assert str(F.NewTensor(n).anno) == ' -> 1^'
    lens = IRObject(value=[3, 5], is_constant=False)
    op = F.NewTensor(lens)
    assert str(op.anno) == ' -> 2^'
    assert op.output(0).dim_tracks[0].deps == [lens.value_track.value_id]
