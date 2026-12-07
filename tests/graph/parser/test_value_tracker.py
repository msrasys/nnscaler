#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import tempfile

import pytest
import torch

from nnscaler.graph.parser.converter import convert_model
from nnscaler import register_op, mark_dynamic

from nnscaler.graph.parser.value_tracker import _logger as value_tracker_logger
from nnscaler.graph.function.function import _logger as _function_logger
from nnscaler.ir.cten import IR, IRObject, IRTensor
from nnscaler.graph.function.dimops import IRDimops

from ...utils import replace_all_device_with, catch_log


@replace_all_device_with('cpu')
def test_hidden_dim():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor):
            return x.repeat(4, 1)
    dummy_input = {'x': torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
    module = MyModule()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(module, dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert ir_graph is not None
        assert len(ir_graph.nodes()) == 1
        node = ir_graph.node(0)
        assert str(node.anno) == 'a^ b -> (4^ a^) b'
        dim0_vi = node.input(0).dim_tracks[0].value_id
        dim1_vi = node.input(0).dim_tracks[1].value_id

        assert node.output(0).dim_tracks[0].value_id != dim0_vi
        assert node.output(0).dim_tracks[0].deps == [dim0_vi]
        assert node.output(0).dim_tracks[1].value_id == dim1_vi
        assert node.output(0).dim_tracks[1].deps == []


@replace_all_device_with('cpu')
def test_equiv_class():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor, y: torch.Tensor):
            x = x + 1
            y = y * 2
            return x@y

    dummy_input = {'x': torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), 'y': torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}
    module = MyModule()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(module, dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert ir_graph is not None
        assert len(ir_graph.nodes()) == 3
        x_node = ir_graph.node(0)
        y_node = ir_graph.node(1)
        assert x_node.input(0).dim_tracks[0] is x_node.output(0).dim_tracks[0]
        assert x_node.input(0).dim_tracks[1] is x_node.output(0).dim_tracks[1]

        assert y_node.input(0).dim_tracks[0] is y_node.output(0).dim_tracks[0]
        assert y_node.input(0).dim_tracks[1] is y_node.output(0).dim_tracks[1]

        node = ir_graph.node(-1)
        assert str(node.anno) == 'm k+, k+ n -> m n'
        # the `k` dimension of input 1 should be the same as input 0
        # they are in the same equivalence class
        assert node.input(0).dim_tracks[0] is x_node.input(0).dim_tracks[0]
        assert node.input(0).dim_tracks[1] is x_node.input(0).dim_tracks[1]
        assert node.input(1).dim_tracks[0] is node.input(0).dim_tracks[1]
        assert node.input(1).dim_tracks[1] is y_node.input(0).dim_tracks[1]

        assert node.output(0).dim_tracks[0] is node.input(0).dim_tracks[0]
        assert node.output(0).dim_tracks[1] is node.input(1).dim_tracks[1]


@replace_all_device_with('cpu')
@pytest.mark.parametrize('dynamic_dim', [True, False])
def test_size(dynamic_dim):
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor):
            x = x + 1
            s = x.size()
            y = torch.randn(s)
            return x + y

    dummy_input = {'x': mark_dynamic(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), [0] if dynamic_dim else [])}
    module = MyModule()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(module, dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert ir_graph is not None
        assert len(ir_graph.nodes()) == 4
        size_node = ir_graph.node(1)
        randn_node = ir_graph.node(2)

        assert size_node.output(0)[0].value_track is ir_graph.inputs()[0].dim_tracks[0]
        assert size_node.output(0)[0].value_track.is_constant != (dynamic_dim is True)
        assert size_node.output(0)[1].value_track is ir_graph.inputs()[0].dim_tracks[1]
        assert size_node.output(0)[1].value_track.is_constant is True

        # dim tracks of randn node is from equivalence class originally from torch.add
        assert randn_node.output(0).dim_tracks[0] is ir_graph.inputs()[0].dim_tracks[0]
        assert randn_node.output(0).dim_tracks[0].is_constant != (dynamic_dim is True)
        assert randn_node.output(0).dim_tracks[1] is ir_graph.inputs()[0].dim_tracks[1]
        assert randn_node.output(0).dim_tracks[1].is_constant is True


# Note: the custom op here is just for testing purpose
@register_op('l (2 m) n -> n (2 l) m')
def my_op(x: torch.Tensor) -> torch.Tensor:
    return torch.randn(x.size(2), x.size(0) * 2, x.size(1) // 2)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('dynamic_dim', [True, False])
def test_custom_op(dynamic_dim):
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor):
            x = my_op(x)
            s = x.size()
            y = torch.randn(s)
            return x + y

    dummy_input = {'x': mark_dynamic(torch.randn(2, 2, 2), [0, 2] if dynamic_dim else [])}
    module = MyModule()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(module, dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert ir_graph is not None
        assert len(ir_graph.nodes()) == 4
        my_op_node = ir_graph.node(0)
        size_node = ir_graph.node(1)
        randn_node = ir_graph.node(2)

        assert [t.is_constant for t in ir_graph.inputs()[0].dim_tracks] == [not dynamic_dim, True, not dynamic_dim]

        assert my_op_node.output(0).dim_tracks[0] is ir_graph.inputs()[0].dim_tracks[2]
        assert ir_graph.inputs()[0].dim_tracks[0].value_id in my_op_node.output(0).dim_tracks[1].deps
        assert ir_graph.inputs()[0].dim_tracks[1].value_id in my_op_node.output(0).dim_tracks[2].deps

        assert [t.is_constant for t in my_op_node.outputs()[0].dim_tracks] == [not dynamic_dim, not dynamic_dim, True]

        assert size_node.output(0)[0].value_track is my_op_node.output(0).dim_tracks[0]
        assert size_node.output(0)[1].value_track is my_op_node.output(0).dim_tracks[1]
        assert size_node.output(0)[2].value_track is my_op_node.output(0).dim_tracks[2]

        assert [t.value_track.is_constant for t in size_node.output(0)] == [not dynamic_dim, not dynamic_dim, True]

        # dim tracks of randn node is from equivalence class originally from torch.add
        assert randn_node.output(0).dim_tracks[0] is my_op_node.output(0).dim_tracks[0]
        # assert randn_node.output(0).dim_tracks[0].is_constant != (dynamic_dim is True)
        assert randn_node.output(0).dim_tracks[1] is my_op_node.output(0).dim_tracks[1]
        assert randn_node.output(0).dim_tracks[2] is my_op_node.output(0).dim_tracks[2]

        assert [t.is_constant for t in randn_node.outputs()[0].dim_tracks] == [not dynamic_dim, not dynamic_dim, True]


# Note: the custom op here is just for testing purpose
@register_op('l l -> l l')
def my_identity(x: torch.Tensor) -> torch.Tensor:
    return x


@replace_all_device_with('cpu')
def test_custom_op2():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x: torch.Tensor):
            return my_identity(x)

    dummy_input = {'x': torch.randn(2, 2)}
    module = MyModule()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(module, dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert ir_graph is not None
        assert len(ir_graph.nodes()) == 1
        my_op_node = ir_graph.node(0)

        assert ir_graph.inputs()[0].dim_tracks[1] is ir_graph.inputs()[0].dim_tracks[0]
        assert my_op_node.output(0).dim_tracks[0] is ir_graph.inputs()[0].dim_tracks[0]
        assert my_op_node.output(0).dim_tracks[1] is ir_graph.inputs()[0].dim_tracks[1]


@replace_all_device_with('cpu')
def test_len_dynamic_dim():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            n = len(x)
            return x + torch.zeros(n, 3)

    dummy_input = {'x': mark_dynamic(torch.randn(4, 3), [0])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=True)
        len_nodes = [n for n in ir_graph.nodes() if n.signature == 'builtins.len']
        assert len(len_nodes) == 1
        assert len_nodes[0].output(0).value_track is ir_graph.inputs()[0].dim_tracks[0]
        assert not len_nodes[0].output(0).is_constant


@replace_all_device_with('cpu')
def test_expand_as_dynamic():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1, 1, 4))

        def forward(self, x: torch.Tensor):
            return self.scale.expand_as(x)

    # Trace with dynamic batch_size=1 to ensure static dim 1 on `self.scale`
    # does not alias or flip `x.dim_tracks[0].is_constant`.
    dummy_input = {'x': mark_dynamic(torch.randn(1, 6, 4, requires_grad=True), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=True)
        nodes = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.expand_as']
        assert len(nodes) == 1
        node = nodes[0]
        x_in = ir_graph.inputs()[0]
        scale_in = node.input(0)
        # a single op consuming `x`, so it runs on local shards of `x`
        assert str(node.anno) == '1^ 1^ c, a b c -> a b c'
        assert node.input(1).tid == x_in.tid
        assert [dt.is_constant for dt in scale_in.dim_tracks] == [True, True, True]
        assert [dt.is_constant for dt in x_in.dim_tracks] == [False, False, True]
        # the output has exactly the dims of `x`
        assert all(o is i for o, i in zip(node.output(0).dim_tracks, x_in.dim_tracks))
        ir_graph.backward()


@replace_all_device_with('cpu')
def test_view_partition_with_irobject_minus_one():
    from nnscaler.graph.function import function as F
    from nnscaler.ir.cten import IRObject
    from nnscaler.ir.tensor import IRFullTensor

    # Static -1 dim alongside a partitioned dynamic dim:
    # resolve the static -1 to its constant size (32 // 8 == 4),
    # and use -1 to infer the sharded dynamic dim at runtime.
    full_x = IRFullTensor((2, 6, 32))
    full_x.dim_tracks[0].is_constant = False
    full_x.dim_tracks[1].is_constant = False
    x = full_x.tosub()
    b = IRObject(value=2, value_track=full_x.dim_tracks[0])
    sq = IRObject(value=6, value_track=full_x.dim_tracks[1])
    neg1 = IRObject(value=-1, is_constant=True)
    op = F.View(x, b, sq, neg1, 8)
    op.set_output(0, IRFullTensor((2, 6, 4, 8)).tosub())
    sub_nodes = op.algorithm('dim').instantiate(idx=0, dim=1, num=2)
    for sub in sub_nodes:
        assert sub.kwargs['size'][0] == b
        assert sub.kwargs['size'][1] == -1
        assert sub.kwargs['size'][2] == 4
        assert sub.kwargs['size'][3] == 8

    # A dynamic size entry cannot be rewritten for the partitioned length while -1 is taken,
    # so its dim is frozen instead of baking a trace value; the -1 dim is still partitionable.
    full_y = IRFullTensor((6, 8))
    full_y.dim_tracks[0].is_constant = False
    full_y.dim_tracks[1].is_constant = False
    y = full_y.tosub()
    s0 = IRObject(value=6, value_track=full_y.dim_tracks[0])
    op2 = F.View(y, s0, neg1)
    op2.set_output(0, IRFullTensor((6, 8)).tosub())
    assert str(op2.anno) == 'a^ b -> a^ b'
    assert not op2.algorithm('dim').satisfy(idx=0, dim=0, num=2)


@replace_all_device_with('cpu')
def test_dynamic_question_mark_and_unregistered_ops():
    import torch.nn.functional as F

    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            t_trunc = x[:, :6, :]
            t_shift = x[:, :-1, :]
            t_cat = torch.cat([x, x], dim=1)
            t_pad = F.pad(x, (0, 0, 0, 2))
            t_narrow = x.narrow(1, 0, 6)
            return t_trunc, t_shift, t_cat, t_pad, t_narrow

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        t_trunc, t_shift, t_cat, t_pad, t_narrow = ir_graph.outputs()

        # Truncation x[:, :6] must not alias x's seq dim even when trace seq == 6.
        assert t_trunc.dim_tracks[0] is x_in.dim_tracks[0]
        assert not t_trunc.dim_tracks[1].is_constant
        assert t_trunc.dim_tracks[1] is not x_in.dim_tracks[1]
        assert t_trunc.dim_tracks[2].is_constant

        seq_id = x_in.dim_tracks[1].value_id

        # Shift x[:, :-1] gets a new dynamic track depending on x's seq dim.
        assert not t_shift.dim_tracks[1].is_constant
        assert seq_id in t_shift.dim_tracks[1].deps

        # Cat and Pad mark derived dim with '?' (dynamic) depending on x's seq dim, while keeping dim 2 static.
        assert not t_cat.dim_tracks[1].is_constant
        assert seq_id in t_cat.dim_tracks[1].deps
        assert t_cat.dim_tracks[2].is_constant

        assert not t_pad.dim_tracks[1].is_constant
        assert seq_id in t_pad.dim_tracks[1].deps
        assert t_pad.dim_tracks[2].is_constant

        # Unregistered op (torch.narrow) conservatively marks all output dims dynamic.
        assert all(not dt.is_constant for dt in t_narrow.dim_tracks)



@replace_all_device_with('cpu')
def test_view_dynamic_dim_one_and_partition():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b, s, _ = x.shape
            return x.view(b, s, 4, 8)

    dummy_input = {'x': mark_dynamic(torch.randn(1, 6, 32), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=True)
        view_node = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        x_in = ir_graph.inputs()[0]
        # Dynamic batch_size=1 must preserve equivalence with input dim 0.
        assert view_node.output(0).dim_tracks[0] is x_in.dim_tracks[0]
        assert not view_node.output(0).dim_tracks[0].is_constant
        assert view_node.output(0).dim_tracks[1] is x_in.dim_tracks[1]
        assert not view_node.output(0).dim_tracks[1].is_constant

        # Partitioning along dynamic dim 1 infers the sharded size via -1 instead of baking an int.
        sub_nodes = ir_graph.partition(view_node, view_node.algorithm('dim'), idx=0, dim=1, num=2)
        for sub in sub_nodes:
            assert sub.kwargs['size'][1] == -1
            assert not sub.kwargs['size'][0].is_constant
            assert sub.kwargs['size'][2] == 4
            assert sub.kwargs['size'][3] == 8



# Note: the custom op here is just for testing purpose
@register_op('a b -> a ?')
def my_unknown_last_dim(x: torch.Tensor) -> torch.Tensor:
    return x


@replace_all_device_with('cpu')
def test_question_mark_dims_constness():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return torch.nonzero(x), my_unknown_last_dim(x)

    dummy_input = {'x': torch.tensor([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        assert all(dt.is_constant for dt in x_in.dim_tracks)
        x_ids = {dt.value_id for dt in x_in.dim_tracks}
        nonzero_out, unknown_out = ir_graph.outputs()

        # the number of nonzero elements depends on the input data,
        # so it is dynamic even with constant inputs, while the number of dims is constant
        assert not nonzero_out.dim_tracks[0].is_constant
        assert set(nonzero_out.dim_tracks[0].deps) == x_ids
        assert nonzero_out.dim_tracks[1].is_constant

        # other '?' dims are derived from the inputs: constant here, so a static model stays static
        assert unknown_out.dim_tracks[0] is x_in.dim_tracks[0]
        assert unknown_out.dim_tracks[1].is_constant
        assert set(unknown_out.dim_tracks[1].deps) == x_ids

    # and dynamic with a dynamic input
    dummy_input = {'x': mark_dynamic(torch.randn(2, 3), [1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        assert not ir_graph.outputs()[1].dim_tracks[1].is_constant


@replace_all_device_with('cpu')
def test_split_1d_dynamic():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.split(3)

    # The anno of a 1-D dynamic split is '?^ -> ?^, ?^',
    # which is the same as tensor-level '?' and must not be skipped by the value tracker.
    dummy_input = {'x': mark_dynamic(torch.randn(6), [0])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        for out in ir_graph.outputs():
            assert not out.dim_tracks[0].is_constant
            assert x_in.dim_tracks[0].value_id in out.dim_tracks[0].deps

    class BySections(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.split([3, 3])

    # constant sections give constant outputs, since the split only works for a dim of their sum
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(BySections(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    split = [n for n in ir_graph.nodes() if n.signature == 'torch.split'][0]
    assert str(split.anno) == '?^ -> 3^, 3^'
    assert all(out.dim_tracks[0].is_constant for out in ir_graph.outputs())


@replace_all_device_with('cpu')
def test_unregistered_op_does_not_make_constant_dims_dynamic():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = torch.nn.Linear(8, 8)

        def forward(self, x: torch.Tensor):
            # torch.narrow is not registered, so all its output dims are conservatively dynamic,
            # including the hidden dim.
            x = x + torch.narrow(x, 1, 0, x.size(1))
            b, s, _ = x.shape
            return x.view(b, s, -1, 4) + self.l(x).view(b, s, -1, 4)

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        weight = [t for t in ir_graph.attributes() if t.shape == (8, 8)][0]
        # The hidden dim equals the static input dim and the weight dims, so it stays constant.
        assert [dt.is_constant for dt in x_in.dim_tracks] == [False, False, True]
        assert all(dt.is_constant for dt in weight.dim_tracks)

        # The static -1 of the view can be resolved, so partitioning the dynamic seq dim works.
        view_node = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        sub_nodes = ir_graph.partition(view_node, view_node.algorithm('dim'), idx=0, dim=1, num=2)
        for sub in sub_nodes:
            assert sub.kwargs['size'][1] == -1
            assert sub.kwargs['size'][2] == 2


@replace_all_device_with('cpu')
def test_dynamic_input_stays_dynamic_when_equivalent_to_constant():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # constant length that happens to equal the traced dynamic lengths
            self.table = torch.nn.Parameter(torch.zeros(1, 6, 8))

        def forward(self, x: torch.Tensor, n: int):
            # x's seq dim may be 1 at runtime and broadcast against the table,
            # so it must not become constant through the shared identifier.
            y = x + self.table
            z = torch.zeros(1, n, 8) + self.table
            return y, z

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1]), 'n': 6}
    with tempfile.TemporaryDirectory() as tempdir, \
            catch_log(value_tracker_logger, 'WARNING') as log_stream:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        # x's seq dim, n and the table dim are in one equivalence class,
        # so it is warned once, at the add that first makes them equal.
        assert log_stream.getvalue().count('is found equal to a constant') == 1
        assert 'x + self.table' in log_stream.getvalue()
        x_in, n_in = ir_graph.inputs()
        # dim marked by mark_dynamic
        assert [dt.is_constant for dt in x_in.dim_tracks] == [False, False, True]
        # non-tensor graph input
        assert not n_in.value_track.is_constant
        zeros_node = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.zeros'][0]
        assert not zeros_node.output(0).dim_tracks[1].is_constant


@replace_all_device_with('cpu')
def test_reshape_merged_dim_depends_on_all_merged_dims():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b, s, d = x.shape
            return x.view(b * s, d)

    # Only seq is dynamic, and the merged dim depends on it.
    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        out = ir_graph.outputs()[0]
        # the merged dim is given by the size argument b * s, so it has exactly its track
        view_node = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        assert out.dim_tracks[0] is view_node.kwargs['size'][0].value_track
        assert not out.dim_tracks[0].is_constant
        assert out.dim_tracks[1] is x_in.dim_tracks[2]


@replace_all_device_with('cpu')
def test_reshape_merges_dynamic_dim_traced_as_one():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.view(-1, x.size(-1))

    # Dynamic batch traced as 1 is merged into the first output dim,
    # so that dim must not become equivalent to the static seq dim.
    dummy_input = {'x': mark_dynamic(torch.randn(1, 6, 8), [0])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        out = ir_graph.outputs()[0]
        assert [dt.is_constant for dt in x_in.dim_tracks] == [False, True, True]
        assert not out.dim_tracks[0].is_constant
        assert x_in.dim_tracks[0].value_id in out.dim_tracks[0].deps
        assert out.dim_tracks[1] is x_in.dim_tracks[2]


@replace_all_device_with('cpu')
def test_pad_by_dynamic_size():
    import torch.nn.functional as F

    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            p = n - x.size(1)  # dynamic, traced as 0
            return F.pad(x, (0, 0, 0, p)), F.pad(x, (0, p))

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1]), 'n': 6}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        pad_seq, pad_last = ir_graph.outputs()
        # dynamic dim padded by a dynamic size traced as 0: not the same as the input dim
        assert not pad_seq.dim_tracks[1].is_constant
        assert pad_seq.dim_tracks[1] is not x_in.dim_tracks[1]
        assert x_in.dim_tracks[1].value_id in pad_seq.dim_tracks[1].deps
        # static dim padded by a dynamic size: dynamic
        assert x_in.dim_tracks[2].is_constant
        assert not pad_last.dim_tracks[2].is_constant


@replace_all_device_with('cpu')
def test_reshape_merges_dynamic_dims():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor):
            b, s = x.shape
            # both merged dims are dynamic
            flat = x.view(b * s)
            # a trailing dynamic dim traced as 1 is merged into the first dim
            flat_y = y.view(-1)
            return flat, flat_y

    dummy_input = {
        'x': mark_dynamic(torch.randn(2, 6), [0, 1]),
        'y': mark_dynamic(torch.randn(6, 1), [1]),
    }
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in, y_in = ir_graph.inputs()
        flat, flat_y = ir_graph.outputs()
        view_x, view_y = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view']
        # the merged output dim refers to every dynamic input dim in its annotation
        assert str(view_x.anno) == 'a b^ -> (a b^)'
        # the merged dim is given by the size argument b * s, so it has exactly its track
        assert flat.dim_tracks[0] is view_x.kwargs['size'][0].value_track
        assert not flat.dim_tracks[0].is_constant
        # y's static dim 0 stays constant, and the merged dim depends on y's dynamic dim 1
        assert y_in.dim_tracks[0].is_constant
        assert flat_y.dim_tracks[0] is not y_in.dim_tracks[0]
        assert not flat_y.dim_tracks[0].is_constant
        assert y_in.dim_tracks[1].value_id in flat_y.dim_tracks[0].deps


@replace_all_device_with('cpu')
def test_conv_unfold_topk_dynamic_dims():
    import torch.nn.functional as F

    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(8, 8, 3, padding=2, groups=8)
            self.conv2d = torch.nn.Conv2d(4, 4, 3, padding='same')

        def forward(self, x: torch.Tensor, img: torch.Tensor):
            c1 = self.conv1d(x)  # (b, 8, s) -> (b, 8, s + 2)
            c2 = self.conv2d(img)  # 'same' keeps the spatial dims
            u = F.unfold(img, 2)
            t = torch.topk(x, x.size(-1) // 2, dim=-1)[0]
            return c1, c2, u, t

    dummy_input = {
        'x': mark_dynamic(torch.randn(2, 8, 6), [0, 2]),
        'img': mark_dynamic(torch.randn(2, 4, 6, 6), [2]),
    }
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in, img_in = ir_graph.inputs()
        c1, c2, u, t = ir_graph.outputs()
        # output spatial dims are derived from the dynamic input spatial dims
        assert not c1.dim_tracks[2].is_constant
        assert x_in.dim_tracks[2].value_id in c1.dim_tracks[2].deps
        assert c1.dim_tracks[1].is_constant
        assert c2.dim_tracks[2] is img_in.dim_tracks[2]
        assert c2.dim_tracks[3].is_constant
        assert not u.dim_tracks[2].is_constant
        assert img_in.dim_tracks[2].value_id in u.dim_tracks[2].deps
        # the topk dim has the dynamic length k
        assert not t.dim_tracks[2].is_constant
        assert t.dim_tracks[0] is x_in.dim_tracks[0]


@replace_all_device_with('cpu')
def test_reshape_output_dynamic_dim_traced_as_one():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b = x.size(0)
            y = x.view(-1)
            # b is dynamic and traced as 1 on the output side
            return y.view(b, 6)

    dummy_input = {'x': mark_dynamic(torch.randn(1, 6), [0])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        out = ir_graph.outputs()[0]
        # dim 0 is b, dim 1 is the static 6 given by the size argument
        assert not out.dim_tracks[0].is_constant
        assert out.dim_tracks[1].is_constant
        assert out.dim_tracks[1] is not x_in.dim_tracks[0]


@replace_all_device_with('cpu')
def test_squeeze_dynamic_dim_traced_as_one():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.squeeze(0)

    # squeezing a dynamic dim traced as 1 changes the output rank at runtime if it is larger, which is warned
    dummy_input = {'x': mark_dynamic(torch.randn(1, 6), [0])}
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    assert 'squeeze removes dynamic dimension 0' in log_stream.getvalue()


@replace_all_device_with('cpu')
def test_unfold_dynamic_kernel_size():
    import torch.nn.functional as F

    class MyModule(torch.nn.Module):
        def forward(self, img: torch.Tensor, k: int):
            return F.unfold(img, k)

    # the kernel size is a non-tensor graph input, so it is dynamic
    dummy_input = {'img': torch.randn(2, 4, 6, 6), 'k': 2}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        img_in, k_in = ir_graph.inputs()
        out = ir_graph.outputs()[0]
        unfold_node = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.unfold'][0]
        # the output channel dim (C * k * k) and L both change with k
        assert str(unfold_node.anno) == 'N C^ 6^ 6^ -> N ?^ ?^'
        assert not out.dim_tracks[1].is_constant
        assert k_in.value_track.value_id in out.dim_tracks[1].deps
        assert not out.dim_tracks[2].is_constant
        # the batch dim is still partitionable and equal to the input one
        assert out.dim_tracks[0] is img_in.dim_tracks[0]
        # the kernel size containing a dynamic object is kept as given
        assert unfold_node.kwargs['kernel_size'] is not None and IR.contains_object(unfold_node.kwargs['kernel_size'])

    class TupleKernel(torch.nn.Module):
        def forward(self, img: torch.Tensor, k: int):
            return F.unfold(img, (k, 3))

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(TupleKernel(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        unfold_node = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.unfold'][0]
        kernel_size = unfold_node.kwargs['kernel_size']
        assert isinstance(kernel_size[0], IRObject) and not kernel_size[0].is_constant and kernel_size[1] == 3



# Note: the custom op here is just for testing purpose
@register_op('? -> ?')
def my_opaque(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@replace_all_device_with('cpu')
def test_conservative_dynamic_dims_do_not_break_models():
    class Unregistered(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(8, 24)

        def forward(self, x: torch.Tensor):
            # torch.roll is not registered, so its outputs are conservatively dynamic,
            # including the static hidden dim split below.
            h = torch.roll(self.qkv(x), 1, 1)
            q, k, v = h.split(8, dim=-1)
            return (q * k * v).sum()

    class Opaque(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            a, b = torch.split(my_opaque(x), 4, dim=2)
            return a + b

    # an inferred dynamic dim only warns when split by a constant size
    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(Unregistered(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        split_node = [n for n in ir_graph.nodes() if 'split' in n.signature][0]
        assert len(split_node.outputs()) == 3

    # '?' of an op with constant inputs keeps a static model static
    dummy_input = {'x': torch.randn(2, 3, 8)}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(Opaque(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        for node in ir_graph.nodes():
            for t in node.outputs():
                if hasattr(t, 'dim_tracks'):
                    assert all(dt.is_constant for dt in t.dim_tracks), node


@replace_all_device_with('cpu')
def test_dynamic_dims_from_negative_dims_and_dynamic_sizes():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = torch.nn.Parameter(torch.randn(1, 6, 4))

        def forward(self, x: torch.Tensor, n: int):
            c = torch.cat([x, x], dim=-1)
            p, q = x.chunk(2, dim=-1)
            # static table sliced by a dynamic length, traced equal to the table length
            s = self.pos[:, :n] * 2
            a, b = torch.split(self.pos, [n - 3, 9 - n], dim=1)
            ls = torch.linspace(0, 1, x.size(-1))
            eye = torch.eye(x.size(-1))
            return c, p, s, a, ls, eye

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6), [1]), 'n': 6}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in, n_in = ir_graph.inputs()
        c, p, s, a, ls, eye = ir_graph.outputs()
        pos = [t for t in ir_graph.attributes() if t.shape == (1, 6, 4)][0]
        # negative dims
        assert not c.dim_tracks[1].is_constant and not p.dim_tracks[1].is_constant
        # dynamic slice end and split sections
        assert not s.dim_tracks[1].is_constant and s.dim_tracks[1] is not pos.dim_tracks[1]
        assert all(dt.is_constant for dt in pos.dim_tracks)
        assert not a.dim_tracks[1].is_constant
        # dynamic creation sizes have the size tracks
        assert ls.dim_tracks[0] is x_in.dim_tracks[1]
        assert eye.dim_tracks[0] is x_in.dim_tracks[1] and eye.dim_tracks[1] is x_in.dim_tracks[1]
        assert not x_in.dim_tracks[1].is_constant


@replace_all_device_with('cpu')
def test_view_dynamic_size_args():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor, n: int):
            return x.view(n, -1, 4), y.view(2, y.size(0), 4)

    dummy_input = {'x': torch.randn(8, 4), 'y': mark_dynamic(torch.randn(2, 8), [0]), 'n': 2}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in, y_in, n_in = ir_graph.inputs()
        out_n, out_y = ir_graph.outputs()
        # n and the -1 inferred from it are dynamic, the literal 4 is constant
        assert [dt.is_constant for dt in out_n.dim_tracks] == [False, False, True]
        assert out_n.dim_tracks[0] is n_in.value_track
        # the dim given by y.size(0) has its track
        assert out_y.dim_tracks[1] is y_in.dim_tracks[0]
        # the dynamic n only matches the static input dim by chance, so the view cannot be partitioned
        view_node = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        assert not view_node.algorithm('dim').satisfy(idx=0, dim=0, num=2)


# Note: the custom ops here are just for testing purpose
@register_op('? -> ?', data_dependent_shape=True)
def my_select_positive(x: torch.Tensor) -> torch.Tensor:
    return x[x > 0]


@register_op('? -> ?')
def my_select_positive_undeclared(x: torch.Tensor) -> torch.Tensor:
    return x[x > 0]


@replace_all_device_with('cpu')
def test_data_dependent_shape():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            idx = torch.tensor([0, 1])
            return x[x > 0], my_select_positive(x), my_select_positive_undeclared(x), x[idx, idx]

    # all input dims are constant
    dummy_input = {'x': torch.tensor([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        masked, declared, undeclared, gathered = ir_graph.outputs()
        # the length depends on the mask data
        assert not masked.dim_tracks[0].is_constant
        assert not declared.dim_tracks[0].is_constant
        # without the declaration, '?' is taken as derived from the (constant) inputs
        assert undeclared.dim_tracks[0].is_constant
        # indexing by int tensors gives a length from the index shapes
        assert gathered.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_dims_matching_by_chance_when_tracing():
    class Broadcast(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.randn(1, 8))

        def forward(self, x: torch.Tensor, n: int):
            # x[:n] has a dynamic length traced as 1, which the static bias broadcasts to
            return x[:n] + self.bias

    class Views(torch.nn.Module):
        def forward(self, x: torch.Tensor, z: torch.Tensor, y: torch.Tensor):
            # a dynamic size traced equal to a static input dim
            a = x.view(z.size(0) // 2, -1)
            # a dim marked dynamic traced equal to a literal size
            b = y.view(2, y.size(0), 4)
            return a, b.split(1, dim=0)[0]

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(Broadcast(), {'x': torch.randn(4, 8), 'n': 1},
                                 attr_savedir=tempdir, constant_folding=False)
        out = ir_graph.outputs()[0]
        bias = [t for t in ir_graph.attributes() if t.shape == (1, 8)][0]
        assert not out.dim_tracks[0].is_constant
        assert all(dt.is_constant for dt in bias.dim_tracks)

    dummy_input = {
        'x': torch.randn(2, 4),
        'z': mark_dynamic(torch.randn(4, 2), [0]),
        'y': mark_dynamic(torch.randn(2, 8), [0]),
    }
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(Views(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in, z_in, y_in = ir_graph.inputs()
        a, b = ir_graph.outputs()
        view_a = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        # both dims of `a` depend on the dynamic size, which stays dynamic
        assert [dt.is_constant for dt in a.dim_tracks] == [False, False]
        assert not view_a.kwargs['size'][0].is_constant
        assert all(dt.is_constant for dt in x_in.dim_tracks)
        # the literal 2 is constant, and the dim given by y.size(0) is y's dim
        assert b.dim_tracks[0].is_constant
        assert b.dim_tracks[1] is y_in.dim_tracks[0]


@replace_all_device_with('cpu')
def test_reshape_group_first_dims_dynamic_mismatch():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            # (4, s) -> (s, 4): the traced lengths align the static 4 with s
            return x.view(-1, 4)

    dummy_input = {'x': mark_dynamic(torch.randn(4, 2), [1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        x_in = ir_graph.inputs()[0]
        out = ir_graph.outputs()[0]
        assert not out.dim_tracks[0].is_constant
        assert out.dim_tracks[1].is_constant
        assert x_in.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_reshape_dynamic_size_partial_freeze():
    class ViewN(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            return x.view(n, -1, 8)

    class ReshapeSize(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.reshape(x.size(0), -1, 4, 8)

    for marked in ([], [0]):
        dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), marked), 'n': 2}
        with tempfile.TemporaryDirectory() as tempdir:
            ir_graph = convert_model(ViewN(), dummy_input, attr_savedir=tempdir, constant_folding=False)
        view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
        # the dims given by n and -1 cannot be matched to the input dims,
        # but the static trailing dim is still partitionable
        assert str(view.anno) == ('2^' if not marked else '?^') + ' 6^ a -> ?^ ?^ a'
        assert view.algorithm('dim').satisfy(idx=0, dim=2, num=2)

    dummy_input = {'x': mark_dynamic(torch.randn(4, 6, 32), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(ReshapeSize(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    reshape = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.reshape'][0]
    # the dynamic x.size(0) is taken while -1 infers the other dynamic dim,
    # so the size cannot be rewritten for a partitioned dim 0
    assert str(reshape.anno) == 'a^ b (c 8^) -> a^ b c 8^'
    assert not reshape.algorithm('dim').satisfy(idx=0, dim=0, num=2)


@replace_all_device_with('cpu')
def test_return_type_fields_keep_tracks():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return torch.topk(x, 2, dim=2).values.reshape(-1)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 8), [0])},
                                 attr_savedir=tempdir, constant_folding=False)
    # `.values` is the first output itself, instead of a getattr op with untracked dims
    assert [n.signature for n in ir_graph.nodes()] == ['torch.topk', 'torch.Tensor.reshape']
    assert not ir_graph.outputs()[0].dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_items_of_dynamic_input_object():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, sizes: list):
            return x.view(sizes[0], -1)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(4, 6), 'sizes': [2, 3]},
                                 attr_savedir=tempdir, constant_folding=False)
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    # the item of the (dynamic) input list is dynamic, so it doesn't match the input dims
    assert not view.kwargs['size'][0].is_constant
    assert [dt.is_constant for dt in ir_graph.outputs()[0].dim_tracks] == [False, False]
    assert str(view.anno) == '4^ 6^ -> ?^ ?^'


@replace_all_device_with('cpu')
def test_bitwise_ops():
    class MyModule(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor):
            return (a & b).reshape(-1), a ^ b, torch.bitwise_not(a), a.long() << b.long()

    dummy_input = {'a': mark_dynamic(torch.ones(2, 6, dtype=torch.bool), [0]), 'b': torch.ones(1, 6, dtype=torch.bool)}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    nodes = {n.signature: n for n in ir_graph.nodes()}
    # bitwise ops on tensors are dimops broadcasting as usual
    assert str(nodes['_operator.and_'].anno) == 'a b, 1^ b -> a b'
    assert str(nodes['_operator.xor'].anno) == 'a b, 1^ b -> a b'
    assert str(nodes['torch.bitwise_not'].anno) == 'a b -> a b'
    flat, xor, inv, shift = ir_graph.outputs()
    assert not flat.dim_tracks[0].is_constant
    assert [dt.is_constant for dt in xor.dim_tracks] == [False, True]
    assert [dt.is_constant for dt in inv.dim_tracks] == [False, True]
    # an unregistered python function giving a tensor has unknown dims
    assert nodes['_operator.lshift'].__class__.__name__ == 'IRPyFunc'
    assert not any(dt.is_constant for dt in shift.dim_tracks)


@replace_all_device_with('cpu')
def test_new_creation_ops():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b, s, h = x.shape
            return x.new_zeros(b, s, h).view(b, s, 2, 8)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 16), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    x_in = ir_graph.inputs()[0]
    zeros = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.zeros'][0]
    # static dtype=None uses x's traced dtype and lowers to zeros (no input dependency on x)
    assert len(zeros.inputs()) == 0
    assert zeros.kwargs['dtype'] == x_in.dtype
    assert zeros.output(0).dim_tracks[0] is x_in.dim_tracks[0]
    assert zeros.output(0).dim_tracks[1] is x_in.dim_tracks[1]
    assert zeros.output(0).dim_tracks[2].is_constant
    out = ir_graph.outputs()[0]
    assert [dt.is_constant for dt in out.dim_tracks] == [False, False, True, True]
    # so the view knows the dims are b and s, and keeps them partitionable
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    assert str(view.anno) == 'a b (c 8^) -> a b c 8^'


@replace_all_device_with('cpu')
def test_sdpa_static_mask_keeps_dynamic_dims():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('mask', torch.ones(1, 1, 6, 6, dtype=torch.bool))

        def forward(self, q: torch.Tensor, n: int):
            # q[:n] is traced with n=1, matching the static 1 of the mask by chance
            q = q[:n]
            return q * 2, torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=self.mask)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'q': torch.randn(4, 2, 6, 8), 'n': 1},
                                 attr_savedir=tempdir, constant_folding=False)
    sdpa = [n for n in ir_graph.nodes() if 'scaled_dot_product_attention' in n.signature][0]
    assert str(sdpa.anno) == 'a b f^ e^, a b c^ e^, a b c^ d, 1^ 1^ f^ c^ -> a b f^ d'
    assert not ir_graph.outputs()[0].dim_tracks[0].is_constant
    assert not ir_graph.outputs()[1].dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_reshape_provable_groups():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor):
            # the -1 is always 1, since x.size(1) takes the dynamic dim
            a = x.view(8, -1, x.size(1))
            # the -1 takes the dynamic b with the traced 4, which is not provable
            b = y.view(y.size(0) * 4, -1, 2)
            # the dynamic dim traced as 1 makes the traced groups of (6, s1, s2) -> (6 * s1, s2) unprovable
            c = z.reshape(-1, z.size(2))
            # b and s traced as 1 do not affect the static trailing dim
            d = w.view(w.size(0) * w.size(1), 32)
            return a, b, c, d

    dummy_input = {
        'x': mark_dynamic(torch.randn(8, 6), [1]),
        'y': mark_dynamic(torch.randn(6, 4, 2, 6), [0, 1]),
        'z': mark_dynamic(torch.randn(6, 1, 3), [1, 2]),
        'w': mark_dynamic(torch.randn(1, 1, 32), [0, 1]),
    }
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    views = [n for n in ir_graph.nodes() if n.signature in ('torch.Tensor.view', 'torch.Tensor.reshape')]
    a, b, c, d = ir_graph.outputs()

    assert str(views[0].anno) == 'a b -> a 1^ b'
    assert [dt.is_constant for dt in a.dim_tracks] == [True, True, False]
    # the dynamic entry is rewritten to -1, and the constant -1 to its value
    sub = views[0].algorithm('dim').instantiate(idx=0, dim=1, num=2)[0]
    assert sub.kwargs['size'] == (8, 1, -1)

    assert [dt.is_constant for dt in b.dim_tracks] == [False, False, True]
    assert not any(views[1].algorithm('dim').satisfy(idx=0, dim=k, num=2) for k in range(4))

    assert [dt.is_constant for dt in c.dim_tracks] == [False, False]

    assert str(views[3].anno) == 'a^ b^ c -> (a^ b^) c'
    assert views[3].algorithm('dim').satisfy(idx=0, dim=2, num=2)


@replace_all_device_with('cpu')
def test_static_through_non_shape_objects():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, x: torch.Tensor):
            # the tuple from an unregistered op cannot be folded, but it does not change shapes
            y = self.lin(torch.aminmax(x, dim=1)[0])
            # neither does `self.training`
            z = torch.nn.functional.dropout(y, training=self.training)
            return y.view(2, 2, 8), z, my_select_positive_undeclared(z)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(4, 6, 8)}, attr_savedir=tempdir, constant_folding=False)
    assert all(dt.is_constant for out in ir_graph.outputs() for dt in out.dim_tracks)
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    assert str(view.anno) == '(a 2^) b -> a 2^ b'

    # with a dynamic input, the tensors in the tuple are dynamic
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(4, 6, 8), [0])},
                                 attr_savedir=tempdir, constant_folding=False)
    aminmax = [n for n in ir_graph.nodes() if n.signature == 'torch.aminmax'][0]
    assert not aminmax.output(0)[0].dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_unregistered_data_dependent_ops():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return torch.zeros(torch.masked_select(x, x > 0).size(0)), torch.zeros(torch.unique(x).size(0))

    # constant folding must not bake the traced lengths
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(4, 6)}, attr_savedir=tempdir, constant_folding=True)
    zeros = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.zeros']
    assert len(zeros) == 2
    assert all(not z.kwargs['size'][0].is_constant for z in zeros)


@replace_all_device_with('cpu')
def test_slice_with_constant_length():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            # `:1` has length 1 for any (non-empty) dim, while `:4` is shorter for a short dim
            return x - x[:, :1], x[:, -1:], x[:, :4], x[:, -10:]

    dummy_input = {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    sub = [n for n in ir_graph.nodes() if n.signature == 'torch.sub'][0]
    # the seq dim of x stays partitionable
    assert str(sub.anno) == 'a b c, a 1^ c -> a b c'
    _, last, head, tail = ir_graph.outputs()
    assert last.dim_tracks[1].is_constant
    assert not head.dim_tracks[1].is_constant
    # a start before the beginning is clamped
    assert tail.shape[1] == 6 and not tail.dim_tracks[1].is_constant


@replace_all_device_with('cpu')
def test_elementwise_activation_keeps_tracks():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b, s, h = x.shape
            return torch.nn.functional.mish(x).view(b, s, 2, h // 2)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    assert str(view.anno) == 'a b (c 4^) -> a b c 4^'


@replace_all_device_with('cpu')
def test_reshape_product_dims():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x: torch.Tensor):
            b, s, h = x.shape
            # flatten for the linear, and restore the dims (e.g. in MoE layers)
            y = self.lin(x.view(-1, h))
            return y.view(b, s, -1), y.reshape(b * s, -1), x.view(b, s * h)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 16), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    views = [n for n in ir_graph.nodes() if n.signature in ('torch.Tensor.view', 'torch.Tensor.reshape')]
    # the merged dim is known as b * s
    assert views[0].output(0).dim_tracks[0].sym_expr is not None
    # so the following views can partition it
    assert str(views[1].anno) == '(a 6^) b -> a ?^ b'
    assert str(views[2].anno) == 'a b -> a b'
    assert str(views[3].anno) == 'a b 16^ -> a (b 16^)'
    for view, dims in zip(views[1:], ([0, 1], [0, 1], [0, 1])):
        assert all(view.algorithm('dim').satisfy(idx=0, dim=d, num=2) for d in dims)
    # the sizes are rewritten instead of baking the traced lengths
    sub = views[1].algorithm('dim').instantiate(idx=0, dim=0, num=2)[0]
    assert sub.kwargs['size'][0] == -1 and sub.kwargs['size'][1].tid == views[1].kwargs['size'][1].tid
    assert sub.kwargs['size'][2] == 16
    assert [dt.is_constant for dt in ir_graph.outputs()[0].dim_tracks] == [False, False, True]


@register_op('a b -> ? b')
def my_maybe_head(x: torch.Tensor, full: bool) -> torch.Tensor:
    return x if full else x[:1]


@register_op('a -> a, ?', data_dependent_shape=True)
def my_count_positive(x: torch.Tensor):
    return x, int((x > 0).sum())


@replace_all_device_with('cpu')
def test_dynamic_non_tensor_values():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, full: bool, n: int):
            # a list with a dynamic item is dynamic
            s = list(x.shape)
            s[-1] = 4
            a = torch.zeros(s)
            # an item keeps its track
            b = x.reshape(s[0], 2, -1)
            # bools given as an input or computed from a dynamic value
            c = my_maybe_head(x, full)
            d = my_maybe_head(x, n > 2)
            # a count that depends on the data
            _, cnt = my_count_positive(x[:, 0])
            e = torch.zeros(cnt)
            return a, b, c, d, e

    dummy_input = {'x': mark_dynamic(torch.randn(4, 6), [0]), 'full': True, 'n': 3}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    x_in = ir_graph.inputs()[0]
    a, b, c, d, e = ir_graph.outputs()
    assert [dt.is_constant for dt in a.dim_tracks] == [False, True]
    assert b.dim_tracks[0] is x_in.dim_tracks[0]
    assert not c.dim_tracks[0].is_constant
    assert not d.dim_tracks[0].is_constant
    assert not e.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_whole_dim_slices_and_scalar_creation():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            # the whole dynamic dim is taken, so it keeps its track and stays partitionable
            a = x[:, 0:] * 2
            b = x[:, :x.size(1)] * 2
            # scalar creation ops keep empty size () instead of forcing shape (1,)
            acc = x.new_zeros(())
            bias = torch.full((), 1.0)
            zero = torch.zeros([])
            return a, b, acc + bias + zero + x.sum()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    x_in = ir_graph.inputs()[0]
    slices = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.fullslice']
    assert len(slices) == 2
    for n in slices:
        assert n.output(0).dim_tracks[1] is x_in.dim_tracks[1]
        assert n.algorithm('dim').satisfy(idx=0, dim=1, num=2)
    zeros_nodes = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.zeros']
    assert len(zeros_nodes) == 2
    assert {tuple(n.kwargs['size']) for n in zeros_nodes} == {()}
    assert all(str(n.anno) == ' -> 1^' and n.output(0).dim_tracks[0].is_constant
               and not n.algorithm('dim').satisfy(idx=0, dim=0, num=2) for n in zeros_nodes)
    full_nodes = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.full']
    assert len(full_nodes) == 1 and full_nodes[0].kwargs['size'] == ()
    assert str(full_nodes[0].anno) == ' -> 1^' and full_nodes[0].output(0).dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_sym_expr_of_derived_dims():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(8, 8, kernel_size=3, stride=2, padding=1)

        def forward(self, x: torch.Tensor):
            b, s = x.size(0), x.size(1)
            n = b * s
            return (
                torch.cat([x, x], dim=1), torch.nn.functional.pad(x, (0, 0, 1, 2)),
                x[:, 1:], x[:, :-1], self.conv(x.transpose(1, 2)), torch.zeros(n),
            )

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    x_in = ir_graph.inputs()[0]
    b, s = (f'#{dt.value_id}' for dt in x_in.dim_tracks[:2])
    cat, pad, shift_l, shift_r, conv, zeros = ir_graph.outputs()
    assert cat.dim_tracks[1].sym_expr == ('add', s, s)
    assert pad.dim_tracks[1].sym_expr == ('add', s, 3)
    # constants are folded, with `s - 1` as `s + -1`
    assert shift_l.dim_tracks[1].sym_expr == ('add', s, -1)
    assert shift_r.dim_tracks[1].sym_expr == ('add', s, -1)
    # (s + 2 * 1 - 2 - 1) // 2 + 1
    assert conv.dim_tracks[2].sym_expr == ('add', ('floordiv', ('add', s, -1), 2), 1)
    assert zeros.dim_tracks[0].sym_expr == ('mul', b, s)


@register_op('a -> a n')
def my_tile(x: torch.Tensor, n: int) -> torch.Tensor:
    return x[:, None].expand(-1, n)


@replace_all_device_with('cpu')
def test_kwarg_identifier_keeps_track():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor):
            return my_tile(x, y.size(0))

    dummy_input = {'x': torch.randn(4), 'y': mark_dynamic(torch.randn(3), [0])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    y_in = ir_graph.inputs()[1]
    node = [n for n in ir_graph.nodes() if n.signature.endswith('my_tile')][0]
    # the argument is kept, so the generated code takes the runtime value
    assert isinstance(node.kwargs['n'], IRObject) and not node.kwargs['n'].is_constant
    # and the dim of its identifier has its length
    assert node.output(0).dim_tracks[1] is y_in.dim_tracks[0]


@register_op('(h a) b -> h (a b)')
def my_split_rows(x: torch.Tensor, h: int) -> torch.Tensor:
    return x.reshape(h, -1)


@register_op('a h -> a h')
def my_scale_cols(x: torch.Tensor, h: int) -> torch.Tensor:
    # h is the number of heads, not the length of the dim h
    return x * h


@replace_all_device_with('cpu')
def test_kwarg_identifier_in_input_dims():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, z: torch.Tensor, h: int):
            return my_split_rows(x, h), my_scale_cols(z, h)

    dummy_input = {'x': torch.randn(40, 10), 'z': torch.randn(3, 4), 'h': 4}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    split_node = [n for n in ir_graph.nodes() if n.signature.endswith('my_split_rows')][0]
    h_track = split_node.kwargs['h'].value_track
    rows, cols = ir_graph.outputs()
    assert rows.dim_tracks[0] is h_track
    # a in `(h a)` is 40 // h, which changes with the dynamic h
    assert not rows.dim_tracks[1].is_constant
    # The length of a non-hidden input dim comes from the input,
    # so an argument with the same name is not related to it.
    assert cols.dim_tracks[1] is not h_track and cols.dim_tracks[1].is_constant


@replace_all_device_with('cpu')
def test_reshape_after_derived_dims():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(8, 8, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor):
            b, s = x.size(0), x.size(1)
            # a padded dim is s + 2, kept as a symbol in products
            y = torch.nn.functional.pad(x, (0, 0, 1, 1))
            n = y.size(1)
            a = y.reshape(b, n * 8).view(b, n, 8)
            # a conv keeping the length and a residual make the conv output dim equal to s
            z = self.conv(x.transpose(1, 2)).transpose(1, 2) + x
            c = z.reshape(b, s * 8).view(b, s, 8)
            return a, c

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    x_in = ir_graph.inputs()[0]
    views = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view']
    for view in views:
        assert str(view.anno) == 'a (b 8^) -> a b 8^'
        assert view.algorithm('dim').satisfy(idx=0, dim=1, num=2)
    # the input dim does not get an expression referring to itself
    assert x_in.dim_tracks[1].sym_expr is None


@replace_all_device_with('cpu')
def test_dynamic_list_inputs():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, ids: list, lens: list):
            return x[:, ids], torch.tensor(lens)

    dummy_input = {'x': torch.randn(2, 6, 8), 'ids': [0, 2, 4], 'lens': [3, 5]}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    picked, lens = ir_graph.outputs()
    # the lengths of the input lists can change at runtime
    assert [dt.is_constant for dt in picked.dim_tracks] == [True, False, True]
    assert not lens.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_unbind_keeps_tracks():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(16, 48)

        def forward(self, x: torch.Tensor):
            b, s, c = x.shape
            qkv = self.qkv(x).reshape(b, s, 3, 4, 4).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            return (q * k + v).transpose(1, 2).reshape(b, s, c)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6, 16), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    reshape = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.reshape'][-1]
    assert str(reshape.anno) == 'a b c 4^ -> a b (c 4^)'

    class Unbind1D(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            a, b = x.unbind(0)
            return a + b

    # the outputs of a 1-D tensor are 0-d tensors, which are kept unregistered
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(Unbind1D(), {'x': torch.randn(2)}, attr_savedir=tempdir, constant_folding=False)
    unbind = [n for n in ir_graph.nodes() if n.signature == 'torch.unbind'][0]
    assert not isinstance(unbind, IRDimops)


@replace_all_device_with('cpu')
def test_iteration_keeps_tracks():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, x: torch.Tensor, past: tuple):
            # a loop over the items of a tuple, unrolled by tracing
            outs = [self.lin(t) for t in x.unbind(2)]
            for k, v in past:
                outs.append(k + v)
            return outs

    dummy_input = {
        'x': mark_dynamic(torch.randn(2, 6, 3, 8), [0, 1]),
        'past': ((mark_dynamic(torch.randn(2, 6, 8), [0, 1]), mark_dynamic(torch.randn(2, 6, 8), [0, 1])),),
    }
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    for out in ir_graph.outputs()[0]:
        assert [dt.is_constant for dt in out.dim_tracks] == [False, False, True]


@replace_all_device_with('cpu')
def test_data_dependent_tuple_and_one_hot():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, idx: torch.Tensor):
            # a 1-d nonzero with as_tuple gives a tuple of a single tensor
            pos = torch.nonzero(x > 0, as_tuple=True)[0]
            return pos * 2, torch.nn.functional.one_hot(idx), torch.nn.functional.one_hot(idx, 4).view(-1, 4)

    dummy_input = {'x': torch.randn(6), 'idx': torch.tensor([0, 2, 1])}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    pos, auto_classes, given_classes = ir_graph.outputs()
    assert not pos.dim_tracks[0].is_constant
    # the number of classes is the max index plus 1 for `num_classes=-1`
    assert auto_classes.dim_tracks[0].is_constant and not auto_classes.dim_tracks[1].is_constant
    assert all(dt.is_constant for dt in given_classes.dim_tracks)


@replace_all_device_with('cpu')
def test_view_with_exact_divisions():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b, h, w, c = x.shape
            # window partition: the view fails unless h and w are divisible by 4
            return x.view(b, h // 4, 4, w // 4, 4, c)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 8, 12, 16), [0, 1, 2])},
                                 attr_savedir=tempdir, constant_folding=False)
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    assert str(view.anno) == 'a (b 4^) (c 4^) d -> a b 4^ c 4^ d'
    assert all(view.algorithm('dim').satisfy(idx=0, dim=d, num=2) for d in (0, 3))


@replace_all_device_with('cpu')
def test_dynamic_structure_arguments():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int, idx: torch.Tensor, r: str):
            # which dim is reduced is decided at runtime
            a = torch.amax(x, dim=n)
            # the classes come from the max of the whole tensor
            b = torch.nn.functional.one_hot(idx)
            # a dynamic string reduction decides whether the batch dim is kept
            c = torch.nn.functional.cross_entropy(x[:, 0], idx, reduction=r)
            return a, b, c

    dummy_input = {'x': torch.randn(4, 6, 8), 'n': 1, 'idx': torch.tensor([0, 2, 1, 3]), 'r': 'none'}
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    amax = [n for n in ir_graph.nodes() if n.signature == 'torch.amax'][0]
    # annotation replaced with ? -> ?, not partitionable, with dynamic outputs
    assert str(amax.anno) == '?^ -> ?^'
    assert not amax.algorithm('dim').satisfy(idx=0, dim=0, num=2)
    assert not any(dt.is_constant for dt in amax.output(0).dim_tracks)
    one_hot = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.one_hot'][0]
    assert not one_hot.algorithm('dim').satisfy(idx=0, dim=0, num=2)
    ce = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.cross_entropy'][0]
    assert str(ce.anno) == '?^, ?^ -> ?^'
    assert not ce.algorithm('dim').satisfy(idx=0, dim=0, num=2)
    assert not ce.output(0).dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_crop_to_whole_frames():
    class MyModule(torch.nn.Module):
        def forward(self, w: torch.Tensor):
            b, t = w.shape
            n = t // 16
            # crop to whole frames of 16, then split into frames
            return w[:, :n * 16].reshape(b, n, 16)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'w': mark_dynamic(torch.randn(2, 67), [0, 1])},
                                 attr_savedir=tempdir, constant_folding=False)
    reshape = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.reshape'][0]
    assert str(reshape.anno) == 'a (b 16^) -> a b 16^'
    assert reshape.algorithm('dim').satisfy(idx=0, dim=1, num=2)


@replace_all_device_with('cpu')
def test_dynamic_dim_arguments_of_size_and_gather():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, d: int, idx: torch.Tensor):
            # the dim read or gathered is decided at runtime
            return torch.zeros(x.size(d)), torch.gather(x, d, idx)

    dummy_input = {'x': torch.randn(4, 6), 'd': 1, 'idx': torch.zeros(4, 6, dtype=torch.long)}
    for constant_folding in (False, True):
        with tempfile.TemporaryDirectory() as tempdir:
            ir_graph = convert_model(MyModule(), dummy_input, attr_savedir=tempdir, constant_folding=constant_folding)
        zeros, _ = ir_graph.outputs()
        assert not zeros.dim_tracks[0].is_constant
        gather = [n for n in ir_graph.nodes() if n.signature == 'torch.gather'][0]
        assert str(gather.anno) == '?^, ?^, ?^ -> ?^'
        assert not gather.algorithm('dim').satisfy(idx=0, dim=0, num=2)
        assert not any(dt.is_constant for dt in gather.output(0).dim_tracks)


@replace_all_device_with('cpu')
def test_dynamic_number_of_outputs():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            return x.chunk(n, 1)

    # the traced number of outputs is kept with a warning
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(2, 8), 'n': 2}, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' in log_stream.getvalue()
    # the chunk length depends on the dynamic n
    assert all(not out.dim_tracks[1].is_constant for out in ir_graph.outputs())


@replace_all_device_with('cpu')
def test_split_dynamic_dim_by_dynamic_size():
    class BySize(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            return x.split(n, 1)

    class ByDim(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            # the split size scales with the dim, so there are always 2 outputs
            return x.split(x.size(1) // 2, 1)

    class ByDimAndOther(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            # also depends on another dynamic n, so the number of outputs can change
            return x.split(x.size(1) // n, 1)

    dummy_input = {'x': mark_dynamic(torch.randn(2, 8, 4), [1])}
    # the number of outputs depends on n, which is warned
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        convert_model(BySize(), {**dummy_input, 'n': 4}, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' in log_stream.getvalue()
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        convert_model(ByDimAndOther(), {**dummy_input, 'n': 2}, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' in log_stream.getvalue()
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        ir_graph = convert_model(ByDim(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' not in log_stream.getvalue()
    assert len(ir_graph.outputs()) == 2

    class BySections(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.split([x.size(1) - 4, 4], 1)

    # the dynamic section takes the change of the dim, so the constant section stays constant
    # and a plain list has a fixed number of outputs (no warning)
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        ir_graph = convert_model(BySections(), dummy_input, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' not in log_stream.getvalue()
    first, second = ir_graph.outputs()
    assert [dt.is_constant for dt in first.dim_tracks] == [True, False, True]
    assert [dt.is_constant for dt in second.dim_tracks] == [True, True, True]

    class ByWholeSections(torch.nn.Module):
        def forward(self, x: torch.Tensor, sections: list):
            return x.split(sections, 1)

    # a dynamic whole-container sections input can change length at runtime, so it warns
    with tempfile.TemporaryDirectory() as tempdir, catch_log(_function_logger) as log_stream:
        convert_model(ByWholeSections(), {**dummy_input, 'sections': [4, 4]}, attr_savedir=tempdir, constant_folding=False)
    assert 'has the traced number of outputs' in log_stream.getvalue()


@replace_all_device_with('cpu')
def test_folded_getitem_keeps_held_tracks():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            s = list(x.shape)
            s[-1] = 4
            # s[0] shares the track of x.size(0), held by s,
            # which must not be removed when the getitem is folded
            return x.new_zeros(s), torch.zeros(s[0])

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 6), [1])},
                                 attr_savedir=tempdir, constant_folding=True)
    zeros, vec = ir_graph.outputs()
    assert [dt.is_constant for dt in zeros.dim_tracks] == [True, True]
    assert vec.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_view_sub_op_of_partitioned_derived_dim():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b = x.size(1)
            # the merged dim is 2 * b, which is split back
            y = x.view(2 * b, 8)
            return y.view(2, b, -1)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': mark_dynamic(torch.randn(2, 4, 8), [1])},
                                 attr_savedir=tempdir, constant_folding=False)
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][-1]
    algo = view.algorithm('dim')
    assert algo.satisfy(idx=0, dim=0, num=2)
    # a sub-op gets a shard of the dim, which is not 2 * b
    subs = algo.instantiate(idx=0, dim=0, num=2)
    assert [tuple(sub.output(0).shape) for sub in subs] == [(1, 4, 8), (1, 4, 8)]

    class StaticNested(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.view(2, 4, 16)

    # a shard of a constant dim keeps its constant shard length, so nested partitioning still works
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(StaticNested(), {'x': torch.randn(2, 8, 8)},
                                 attr_savedir=tempdir, constant_folding=False)
    sview = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    sub0 = sview.algorithm('dim').instantiate(idx=0, dim=1, num=2)[0]
    assert str(sub0.anno) == 'a (b 2^) 8^ -> a b 16^'
    assert sub0.algorithm('dim').satisfy(idx=0, dim=1, num=2)


@replace_all_device_with('cpu')
def test_container_object_preserves_item_tracks():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor, sizes: list, n: int):
            s = list(x.shape)  # [b, 6, 8]
            s[-1] = 4
            t = tuple(s)
            sub = s[:2]  # [b, 6]
            dyn_sub = x.shape[n:]  # dynamic start -> positions can shift at runtime
            p_pad = [0, 0, 0, 0]
            p_pad[2] = x.size(0)
            return (
                torch.zeros(t),
                torch.zeros(len(t)),
                torch.zeros(t[2]),
                torch.zeros(tuple(sizes)),
                y.expand(sub),
                torch.zeros(dyn_sub),
                torch.nn.functional.pad(x, p_pad),
            )

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            MyModule(),
            {
                'x': mark_dynamic(torch.randn(2, 6, 8), [0]),
                'y': torch.randn(1, 6),
                'sizes': [2, 4],
                'n': 1,
            },
            attr_savedir=tempdir,
            constant_folding=False,
        )
    x_dim0 = ir_graph.inputs()[0].dim_tracks[0].value_id
    z_t, z_len, z_item, z_in, exp_sub, z_dyn, padded = ir_graph.outputs()
    assert [dt.is_constant for dt in z_t.dim_tracks] == [False, True, True]
    assert z_t.dim_tracks[0].value_id == x_dim0
    assert z_len.dim_tracks[0].is_constant
    assert z_item.dim_tracks[0].is_constant
    assert [dt.is_constant for dt in z_in.dim_tracks] == [False, False]
    assert [dt.is_constant for dt in exp_sub.dim_tracks] == [False, True]
    assert exp_sub.dim_tracks[0].value_id == x_dim0
    assert [dt.is_constant for dt in z_dyn.dim_tracks] == [False, False]
    assert [dt.is_constant for dt in padded.dim_tracks] == [False, False, True]
    # No node output should be a nested IRObject (IRObject holding another IRObject in its value)
    for node in ir_graph.nodes():
        for out in node.outputs():
            if IR.is_object(out):
                assert not IR.contains_object(out.value), f'nested IRObject in {node}: {out}'


@replace_all_device_with('cpu')
def test_dynamic_index_on_tensor_container():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, idx: int):
            chunks = list(x.chunk(2, dim=0))
            picked = chunks[idx] + 1
            chunks[idx] = picked
            return picked, chunks[0]

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(4, 8), 'idx': 0},
                                 attr_savedir=tempdir, constant_folding=False)
    picked, first = ir_graph.outputs()
    assert not picked.dim_tracks[0].is_constant
    assert not first.dim_tracks[0].is_constant
    for node in ir_graph.nodes():
        for out in node.outputs():
            if IR.is_object(out):
                assert not IR.contains_object(out.value), f'nested IRObject in {node}: {out}'


@replace_all_device_with('cpu')
def test_shared_new_output_dim_tracks():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, v: torch.Tensor):
            c0, c1 = x.chunk(2, dim=0)
            d = torch.diag(v, diagonal=1)
            return c0, c1, d

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            MyModule(),
            {'x': mark_dynamic(torch.randn(4, 8), [0]), 'v': mark_dynamic(torch.randn(3), [0])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    c0, c1, diag_out = ir_graph.outputs()
    assert c0.dim_tracks[0].value_id == c1.dim_tracks[0].value_id
    assert diag_out.dim_tracks[0].value_id == diag_out.dim_tracks[1].value_id


@replace_all_device_with('cpu')
def test_dynamic_none_dim_for_reductions():
    class WithAny(torch.nn.Module):
        def forward(self, x: torch.Tensor, dim):
            return torch.sum(x, dim=dim), torch.mean(x, dim=dim), torch.any(x > 0, dim=dim)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(WithAny(), {'x': torch.randn(4, 8), 'dim': None},
                                 attr_savedir=tempdir, constant_folding=False)
    for sig in ('torch.sum', 'torch.mean', 'torch.any'):
        node = [n for n in ir_graph.nodes() if n.signature == sig][0]
        # the dim is kept as the dynamic object (not folded to the traced None),
        # and the reduced dims are unknown
        assert isinstance(node.kwargs['dim'], IRObject) and not node.kwargs['dim'].is_constant
        assert str(node.anno) == '?^ -> ?^'
    for out in ir_graph.outputs():
        assert not out.dim_tracks[0].is_constant

    class WithAmax(torch.nn.Module):
        def forward(self, x: torch.Tensor, dim):
            return torch.sum(x, dim=dim), torch.mean(x, dim=dim), torch.amax(x, dim=dim)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(WithAmax(), {'x': torch.randn(4, 8), 'dim': ()},
                                 attr_savedir=tempdir, constant_folding=False)
    for out in ir_graph.outputs():
        assert not out.dim_tracks[0].is_constant


@replace_all_device_with('cpu')
def test_non_foldable_training_preserved_in_folding_and_partition():
    class MyModule(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            p = 0.1 if self.training else 0.0
            return torch.nn.functional.dropout(x, p=p, training=self.training)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(4, 8)},
                                 attr_savedir=tempdir, constant_folding=True)
    dropout = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.dropout'][0]
    assert IR.is_object(dropout.kwargs['training']) and not dropout.kwargs['training'].is_constant
    assert IR.is_object(dropout.kwargs['p']) and not dropout.kwargs['p'].is_constant
    # Partitioning dropout must keep runtime kwargs instead of baking traced values.
    subs = dropout.algorithm('dim').instantiate(idx=0, dim=0, num=2)
    for sub in subs:
        assert IR.is_object(sub.kwargs['training']) and not sub.kwargs['training'].is_constant
        assert IR.is_object(sub.kwargs['p']) and not sub.kwargs['p'].is_constant


@replace_all_device_with('cpu')
def test_non_foldable_dim_and_review_regressions():
    # 1. Non-foldable dim (e.g. `0 if self.training else 1`) must freeze softmax dims
    #    so column sharding is refused, while static shape constness is preserved.
    class SoftmaxCondDim(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            dim = 0 if self.training else 1
            return torch.nn.functional.softmax(x, dim=dim)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(SoftmaxCondDim(), {'x': torch.randn(4, 8)},
                                 attr_savedir=tempdir, constant_folding=True)
    sm = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.softmax'][0]
    assert str(sm.anno) == 'a^ b^ -> a^ b^'
    assert not sm.algorithm('dim').satisfy(idx=0, dim=1, num=2)
    assert all(dt.is_constant for dt in ir_graph.outputs()[0].dim_tracks)

    # 2. OneHot with dynamic positive num_classes must freeze input dims (may become -1 at runtime).
    class DynOneHot(torch.nn.Module):
        def forward(self, x: torch.Tensor, n: int):
            return torch.nn.functional.one_hot(x, num_classes=n)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(DynOneHot(), {'x': torch.tensor([0, 1, 2, 3]), 'n': 4},
                                 attr_savedir=tempdir, constant_folding=False)
    oh = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.one_hot'][0]
    assert str(oh.anno) == 'a^ -> a^ ?^'
    assert not oh.algorithm('dim').satisfy(idx=0, dim=0, num=2)

    # 3. Partitioning a creator op (`x.new_zeros`) must invoke the 5-arg creator_modifier without TypeError.
    class NewZerosMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.new_zeros((4, 8))

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(NewZerosMod(), {'x': torch.randn(2)},
                                 attr_savedir=tempdir, constant_folding=False)
    zeros = [n for n in ir_graph.nodes() if n.signature == 'nnscaler.runtime.function.zeros'][0]
    subs = zeros.algorithm('dim').instantiate(idx=0, dim=0, num=2)
    assert [sub.kwargs['size'] for sub in subs] == [(2, 8), (2, 8)]

    # 4. `builtins.next` must not be constant-folded when iterating mixed constant/dynamic dims.
    class IterShapeMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            dims = []
            for d in x.shape:
                dims.append(d)
            return torch.zeros(dims[0], dims[1])

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(IterShapeMod(), {'x': mark_dynamic(torch.randn(6, 4), [1])},
                                 attr_savedir=tempdir, constant_folding=True)
    next_nodes = [n for n in ir_graph.nodes() if n.signature == 'builtins.next']
    assert len(next_nodes) == 2
    assert [dt.is_constant for dt in ir_graph.outputs()[0].dim_tracks] == [True, False]

    # 5. Conditional `if self.training else ...` values must stay dynamic through OneHot, Zeros/size(0), and GetItem.
    class CondValuesMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, idx_t: torch.Tensor):
            oh = torch.nn.functional.one_hot(idx_t, num_classes=4 if self.training else -1)
            n = 4 if self.training else 8
            y = torch.zeros(n)
            z = y + torch.ones(y.size(0))
            s = x * x.shape[0 if self.training else 1]
            return oh, z, s

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            CondValuesMod(),
            {'x': torch.randn(4, 8), 'idx_t': torch.tensor([0, 1, 2, 3])},
            attr_savedir=tempdir,
            constant_folding=True,
        )
    oh_node = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.one_hot'][0]
    assert str(oh_node.anno) == 'a^ -> a^ ?^'
    oh_out, z_out, s_out = ir_graph.outputs()
    assert [dt.is_constant for dt in oh_out.dim_tracks] == [True, False]
    assert not z_out.dim_tracks[0].is_constant
    # x.shape picked by a conditional index is a dynamic scalar, which does not change the dims of x
    getitem = [n for n in ir_graph.nodes() if n.signature == '_operator.getitem'][0]
    assert not getitem.output(0).is_constant
    assert all(dt.is_constant for dt in s_out.dim_tracks)

    # 6. Multi-tensor unregistered torch.* ops (e.g. torch.var_mean) must generate backward ops and gradients.
    class VarMeanMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)

        def forward(self, x: torch.Tensor):
            return torch.var_mean(self.fc(x), dim=0)[1].sum()

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(VarMeanMod(), {'x': torch.randn(4, 8)},
                                 attr_savedir=tempdir, constant_folding=False)
    ir_graph.backward(ir_graph.outputs()[0])
    var_mean = [n for n in ir_graph.nodes() if n.signature == 'torch.var_mean'][0]
    assert var_mean.mirror is not None
    fc_linear = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.linear'][0]
    assert fc_linear.mirror is not None


@replace_all_device_with('cpu')
def test_ops_taking_training_keep_static_dims():
    class MyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.drop2d = torch.nn.Dropout2d(0.1)
            self.conv = torch.nn.Conv2d(4, 4, 3)
            self.rrelu = torch.nn.RReLU()
            self.alpha = torch.nn.AlphaDropout(0.1)

        def forward(self, x: torch.Tensor):
            y = self.conv(self.drop2d(x))
            return self.alpha(self.rrelu(y)).sum()

    # `self.training` is not foldable, so an unknown op taking it would make the dims after it dynamic
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(MyModule(), {'x': torch.randn(2, 4, 8, 8)},
                                 attr_savedir=tempdir, constant_folding=True)
    for node in ir_graph.nodes():
        for t in node.inputs() + node.outputs():
            if isinstance(t, IRTensor):
                assert all(dt.is_constant for dt in t.dim_tracks), node
    drop2d = [n for n in ir_graph.nodes() if n.signature == 'torch.nn.functional.dropout2d'][0]
    # a channel shares one mask over the spatial dims, which are not partitioned
    assert str(drop2d.anno) == 'a b c^ d^ -> a b c^ d^'
    assert isinstance(drop2d.kwargs['training'], IRObject)
