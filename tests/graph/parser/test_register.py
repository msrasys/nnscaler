#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import nnscaler
from nnscaler.graph.parser.converter import convert_model, to_fx_graph, to_ir_graph
from nnscaler.profiler.database import get_func, profile
from nnscaler.codegen.emit import FuncEmission
from nnscaler.graph.function.dimops import DimopSplit, TransformRule
from nnscaler.graph.parser.mapping import SignFx2Op
from nnscaler.graph.parser.register import CustomizedOps, _get_torch_op_aliases
from nnscaler.utils import get_full_qualified_name, load_type
from nnscaler.ir.cten import IRObject, IRExpr
import tempfile
import torch
import torch.nn.functional as F
import pytest

from ...utils import replace_all_device_with


def mock_add(x: torch.Tensor, y: torch.Tensor):
    return x + y

nnscaler.register_op('*, * -> *')(mock_add)


@nnscaler.register_op('a b, ? -> a b')
def optional_reference(x, reference=None):
    return x if reference is None else x + reference


def test_annotated_optional_input_uses_python_default():
    from nnscaler.graph.parser.register import CustomizedOps
    from nnscaler.ir.tensor import IRFullTensor
    x = IRFullTensor((2, 4), dtype=torch.float32).tosub()
    op = CustomizedOps.map(__name__ + '.optional_reference')(x)
    assert op.input(1) is None


@nnscaler.register_op('*, * -> *')
def mock_add2(x: torch.Tensor, y: torch.Tensor):
    return x + y


@nnscaler.register_op('(h w^) k^ -> h (w^ k^)')
def mock_view_with_obj(x, h):
    return x.view(h, -1)


def _mock_view_modifier(kwargs, idx, dim, num, subnode_idx):
    kwargs = dict(kwargs)
    kwargs['h'] = kwargs['h'] // num
    return kwargs


@nnscaler.register_op('(h w^) k^ -> h (w^ k^)',
                      transform_rules=(TransformRule([DimopSplit.D(0)], [DimopSplit.D(0)], _mock_view_modifier),))
def mock_view_with_rule(x, h):
    return x.view(h, -1)


@nnscaler.register_op('n l h^ -> (n l) h^')
def mock_flatten_nl(x: torch.Tensor):
    return x.reshape(-1, x.shape[-1])


@nnscaler.register_op('(2 h) b -> h (2 b)')
def mock_halve_double(x: torch.Tensor):
    return x.reshape(x.shape[0] // 2, x.shape[1] * 2)


@nnscaler.register_op(
    'b s h -> b ? h',
    shape_fn=lambda x, stride=2: (
        None,
        x.shape[1] if stride == 1 else (x.shape[1] - 1) // stride + 1,
        1 if x.shape[2] == 1 else None,
    ),
)
def mock_downsample(x: torch.Tensor, stride: int = 2):
    return x[:, ::stride, :]


@nnscaler.register_op(
    'b s h -> b ? h, ?',
    shape_fn=lambda x: ((None, x.shape[1] // 2, None), x.shape[1] // 2),
)
def mock_half_with_len(x: torch.Tensor):
    n = x.shape[1] // 2
    return x[:, :n, :], n


@nnscaler.register_op(
    's -> ? ?',
    shape_fn=lambda x: ((d := x.shape[0] // 2), d),
)
def mock_half_square(x: torch.Tensor):
    n = x.shape[0] // 2
    return x.new_zeros((n, n))


@nnscaler.register_op(
    'b s -> b ?',
    shape_fn=lambda x: (None, x.shape[1] + 99),
)
def mock_bad_shape_fn(x: torch.Tensor):
    return x


@nnscaler.register_op('4 h -> 4 h')
def mock_fixed_first_dim(x: torch.Tensor):
    return x * 2


@nnscaler.register_op(
    'b -> ?',
    shape_fn=lambda x, size: (size[0] * size[1],),
)
def mock_from_size_list(x: torch.Tensor, size: list):
    return x.new_zeros((size[0] * size[1],))


@nnscaler.register_op(
    'b -> ?',
    shape_fn=lambda x, flag: (x.shape[0] if flag else x.shape[0] * 2,),
)
def mock_branch_on_flag(x: torch.Tensor, flag: bool):
    return x if flag else torch.cat([x, x], dim=0)


@nnscaler.register_op(
    's -> ?',
    shape_fn=lambda x: (x.shape[0] // 2,),
)
def mock_half_1d(x: torch.Tensor):
    return x[:x.shape[0] // 2]


@nnscaler.register_op('a, a b -> (a b)')
def mock_merge_ab(w: torch.Tensor, x: torch.Tensor):
    return x.reshape(-1)


@nnscaler.register_op(
    'b s -> b ?',
    shape_fn=lambda x: (x.shape[0], x.shape[1] * 2),
)
def mock_doubler(x: torch.Tensor):
    return torch.cat([x, x], dim=1)


@nnscaler.register_op('1 -> ?', shape_fn=lambda x: (x.ndim,))
def mock_from_scalar_ndim(x: torch.Tensor):
    return x.new_empty((x.ndim,))


@nnscaler.register_op('a -> 1', shape_fn=lambda x: ())
def mock_to_scalar(x: torch.Tensor):
    return x.sum()


@nnscaler.register_op(
    'b -> ?',
    shape_fn=lambda x, cfg: (cfg['ref'].shape[0] // cfg['stride'],),
)
def mock_from_dict_cfg(x: torch.Tensor, cfg: dict):
    return x.new_zeros((cfg['ref'].shape[0] // cfg['stride'],))


@nnscaler.register_op(
    'b -> ?',
    shape_fn=lambda x, cfg: (x.shape[0] if cfg[0] else x.shape[0] * 2,),
)
def mock_branch_on_list_flag(x: torch.Tensor, cfg: list):
    return x if cfg[0] else torch.cat([x, x], dim=0)


class MockAGF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor):
        return x + y

    @staticmethod
    def backward(ctx, grad):
        return grad, grad

nnscaler.register_op('*, * -> *')(MockAGF)


class UnregisteredAGF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


def test_autograd_class_registration_uses_apply_name():
    runtime_fn = CustomizedOps.kOpRuntime[get_full_qualified_name(MockAGF)]
    assert runtime_fn.__self__ is MockAGF
    assert runtime_fn.__name__ == 'apply'


class MockModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        x, y = self.fc(x), self.fc(y)
        return mock_add(x, y)


class MockModel2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        x, y = self.fc(x), self.fc(y)
        return mock_add2(x, y)


class MockModel3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        x, y = self.fc(x), self.fc(y)
        return MockAGF.apply(x, y)


class MockModelObj(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, h: int):
        # x: [40, 10]
        x = self.fc(x)
        return mock_view_with_obj(x, h)


class MockModelConstObj(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        # x: [40, 10]
        x = self.fc(x)
        # a constant IRObject (from the static y) without constant folding
        return mock_view_with_obj(x, y.size(0)), mock_view_with_rule(x, y.size(0))


# passed test
@replace_all_device_with('cpu')
def test_common_register():
    model = MockModel()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)

        # test profiler.database
        for node, p_name in zip(ir_graph.nodes(), ['linear', 'linear', 'mock_add']):
            profile_name = get_func(node)[0].__qualname__
            assert profile_name == p_name, f'{profile_name} should be {p_name}'


@replace_all_device_with('cpu')
def test_common_register2():
    model = MockModel2()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)

        # test profiler.database
        for node, p_name in zip(ir_graph.nodes(), ['linear', 'linear', 'mock_add2']):
            profile_name = get_func(node)[0].__qualname__
            assert profile_name == p_name, f'{profile_name} should be {p_name}'


@replace_all_device_with('cpu')
def test_autograd_register():
    model = MockModel3()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)

        # test profiler.database
        # `MockAGF.apply.__qualname__` is `'Function.apply'` on older PyTorch and `'MockAGF.apply'` on newer PyTorch.
        for node, expected in zip(ir_graph.nodes(), [('linear',), ('linear',), ('Function.apply', 'MockAGF.apply')]):
            profile_name = get_func(node)[0].__qualname__
            assert profile_name in expected, f'{profile_name} should be in {expected}'


@replace_all_device_with('cpu')
def test_register_partition_const_kwarg_identifier():
    model = MockModelConstObj()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(40, 10), 'y': torch.rand(4)}, tempdir, False)

        # the default modifier, and a special one that computes h // num on an IRObject without folding
        for name in ('mock_view_with_obj', 'mock_view_with_rule'):
            node = ir_graph.select(name=name)[0]
            assert isinstance(node.kwargs['h'], IRObject) and node.kwargs['h'].is_constant
            assert node.kwargs['h'].value == 4
            sub_nodes = ir_graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
            for sub_node in sub_nodes:
                h_arg = sub_node.kwargs['h']
                assert isinstance(h_arg, IRExpr) and h_arg.value == 2


@replace_all_device_with('cpu')
def test_register_partition_dynamic_kwarg_identifier():
    model = MockModelObj()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(40, 10), 'h': 4}, tempdir, False)

        node = ir_graph.select(name='mock_view_with_obj')[0]
        # h is a graph input, which can change at runtime, so it is kept as an IRObject
        assert isinstance(node.kwargs['h'], IRObject) and not node.kwargs['h'].is_constant
        sub_nodes = ir_graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
        assert sub_nodes is not None
        for sub_node in sub_nodes:
            # the partitioned h is a runtime IRExpr computed from h, instead of a traced number
            h_arg = sub_node.kwargs['h']
            assert isinstance(h_arg, IRExpr) and h_arg.value == 2
        # nested partitioning chains IRExpr cleanly: ((h // 2) // 2)
        nested = ir_graph.partition(sub_nodes[0], sub_nodes[0].algorithm('dim'), idx=0, dim=0, num=2)
        for sub_node in nested:
            h_arg = sub_node.kwargs['h']
            assert isinstance(h_arg, IRExpr) and h_arg.value == 1


@replace_all_device_with('cpu')
def test_register_partition_dynamic_kwarg_codegen():
    import glob
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.policies import OpPlan, OpPartition, get_pas_ops

    class DynViewModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, h: int):
            return mock_view_with_obj(x, h=h) + mock_view_with_rule(x, h=h)

    def pas_tp(graph, cfg):
        for op in get_pas_ops(graph):
            if op.name in ('mock_view_with_obj', 'mock_view_with_rule'):
                yield OpPlan(op, partition=OpPartition(input=0, dim=0))

    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            DynViewModel(),
            {'x': torch.randn(40, 10), 'h': 4},
            pas_tp,
            ComputeConfig(plan_ngpus=2, runtime_ngpus=2),
            gen_savedir=tempdir,
            load_module=False,
        )
        gencodes = sorted(glob.glob(f'{tempdir}/**/gencode*.py', recursive=True))
        assert len(gencodes) == 2
        for path in gencodes:
            code = open(path).read()
            assert 'mock_view_with_rule(' in code
            # the default modifier checks the runtime h is divisible, the custom one divides it as written
            assert 'mock_view_with_obj(' in code and 'h=nnscaler.runtime.function.exact_div(h_' in code
            assert ' // 2)' in code


@replace_all_device_with('cpu')
def test_creator_partition_container_size_irobject():
    import glob
    from nnscaler.graph.function import function as F_op
    from nnscaler.parallel import ComputeConfig, parallelize
    from nnscaler.policies import OpPlan, OpPartition, get_pas_ops

    # 1. Constant whole-container IRObject size (e.g. constant_folding=False)
    for is_const in (True, False):
        sz_obj = IRObject(name='sz', value=(8, 4), is_constant=is_const)
        op = F_op.Zeros(sz_obj)
        op.set_output(0, op.output(0).tosub())
        subs = op.algorithm('dim').instantiate(idx=0, dim=0, num=2)
        for sub in subs:
            assert isinstance(sub.kwargs['size'], IRExpr) and sub.kwargs['size'].value == (4, 4)
        # nested partition along dim 1
        nested = subs[0].algorithm('dim').instantiate(idx=0, dim=1, num=2)
        for sub in nested:
            assert isinstance(sub.kwargs['size'], IRExpr) and sub.kwargs['size'].value == (4, 2)

    # 2. End-to-end 2-way TP codegen for dynamic whole-container size
    class DynSizeZerosModel(torch.nn.Module):
        def forward(self, sz: tuple):
            return torch.zeros(sz)

    def pas_tp(graph, cfg):
        for op in get_pas_ops(graph):
            if op.signature == 'nnscaler.runtime.function.zeros':
                yield OpPlan(op, partition=OpPartition(input=0, dim=0))

    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            DynSizeZerosModel(),
            {'sz': (8, 4)},
            pas_tp,
            ComputeConfig(plan_ngpus=2, runtime_ngpus=2),
            gen_savedir=tempdir,
            load_module=False,
        )
        gencodes = sorted(glob.glob(f'{tempdir}/**/gencode*.py', recursive=True))
        assert len(gencodes) == 2
        for path in gencodes:
            code = open(path).read()
            assert 'size=nnscaler.runtime.function.partition_size(sz_' in code


@replace_all_device_with('cpu')
def test_register_op_anno_auto_sym_expr():
    from nnscaler import mark_dynamic

    class MergeThenSplit(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            n, l, h = x.shape
            y = mock_flatten_nl(x)
            return y.view(n, l, h)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            MergeThenSplit(),
            {'x': mark_dynamic(torch.randn(2, 6, 8), [0, 1])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    flatten_op = ir_graph.select(name='mock_flatten_nl')[0]
    x_in = ir_graph.inputs()[0]
    n_id = x_in.dim_tracks[0].value_id
    l_id = x_in.dim_tracks[1].value_id
    assert flatten_op.output(0).dim_tracks[0].sym_expr == ('mul', f'#{n_id}', f'#{l_id}')
    view = [n for n in ir_graph.nodes() if n.signature == 'torch.Tensor.view'][0]
    assert str(view.anno) == '(a 6^) b -> a ?^ b'
    assert view.algorithm('dim').satisfy(idx=0, dim=0, num=2)

    class HalveDoubleMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return mock_halve_double(x)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            HalveDoubleMod(),
            {'x': mark_dynamic(torch.randn(6, 4), [0, 1])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    x_in = ir_graph.inputs()[0]
    out = ir_graph.outputs()[0]
    assert out.dim_tracks[0].sym_expr == ('floordiv', f'#{x_in.dim_tracks[0].value_id}', 2)
    assert out.dim_tracks[1].sym_expr == ('mul', f'#{x_in.dim_tracks[1].value_id}', 2)


@replace_all_device_with('cpu')
def test_register_op_shape_fn():
    from nnscaler import mark_dynamic

    class DownsampleMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, v: torch.Tensor):
            y = mock_downsample(x, stride=2)
            z, n = mock_half_with_len(x)
            sq = mock_half_square(v)
            return y, z, torch.zeros(n), sq

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(
            DownsampleMod(),
            {'x': mark_dynamic(torch.randn(2, 8, 4), [1]), 'v': mark_dynamic(torch.randn(6), [0])},
            attr_savedir=tempdir,
            constant_folding=True,
        )
    x_in, v_in = ir_graph.inputs()
    s_id = x_in.dim_tracks[1].value_id
    v_id = v_in.dim_tracks[0].value_id
    y, z, zeros_n, sq = ir_graph.outputs()
    assert [dt.is_constant for dt in y.dim_tracks] == [True, False, True]
    assert y.dim_tracks[1].sym_expr == ('add', ('floordiv', ('add', f'#{s_id}', -1), 2), 1)
    assert z.dim_tracks[1].sym_expr == ('floordiv', f'#{s_id}', 2)
    # Scalar output `n` keeps its dynamic track & sym_expr (not constant-folded)
    assert not zeros_n.dim_tracks[0].is_constant
    assert zeros_n.dim_tracks[0].sym_expr == ('floordiv', f'#{s_id}', 2)
    # Reused SymDim shares the same ValueTrack across dims
    assert sq.dim_tracks[0].value_id == sq.dim_tracks[1].value_id
    assert sq.dim_tracks[0].sym_expr == ('floordiv', f'#{v_id}', 2)

    # Static dims and constant kwargs behave consistently under constant_folding=True and False
    class ConstStrideMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, ref: torch.Tensor):
            return mock_downsample(x, stride=ref.size(0))

    for cf in (True, False):
        with tempfile.TemporaryDirectory() as tempdir:
            g = convert_model(
                ConstStrideMod(),
                {'x': mark_dynamic(torch.randn(2, 8, 1), [1]), 'ref': torch.randn(1)},
                attr_savedir=tempdir,
                constant_folding=cf,
            )
        out = g.outputs()[0]
        assert out.dim_tracks[1].value_id == g.inputs()[0].dim_tracks[1].value_id
        assert out.dim_tracks[2].is_constant

    # Static inputs stay constant with sym_expr=None
    with tempfile.TemporaryDirectory() as tempdir:
        static_graph = convert_model(
            DownsampleMod(),
            {'x': torch.randn(2, 8, 4), 'v': torch.randn(6)},
            attr_savedir=tempdir,
            constant_folding=True,
        )
    for out in static_graph.outputs():
        assert all(dt.is_constant and dt.sym_expr is None for dt in out.dim_tracks)

    # Mismatched shape_fn result raises ValueError
    class BadMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return mock_bad_shape_fn(x)

    with tempfile.TemporaryDirectory() as tempdir, pytest.raises(ValueError, match='does not match traced value'):
        convert_model(BadMod(), {'x': torch.randn(2, 4)}, attr_savedir=tempdir, constant_folding=False)

    # Dynamic SymDim rejects comparisons/conversions, while constant SymDim allows them.
    from nnscaler.graph.parser.register import SymDim, _DynamicArgProxy
    from nnscaler.ir.cten import IRObject, ValueTrack
    dyn_vt = ValueTrack(is_constant=False)
    const_vt = ValueTrack.new([])
    sd_dyn = SymDim(8, f'#{dyn_vt.value_id}', [dyn_vt])
    sd_const = SymDim(8, 8, [const_vt])
    assert sd_const == 8 and sd_const > 1 and bool(sd_const) and int(sd_const) == 8
    assert sd_const in {8, 16} and {8: 'ok'}[sd_const] == 'ok'
    assert str(sd_const) == '8' and f'{sd_const}' == '8'
    for use in (
        lambda d: d == 8, lambda d: d > 1, lambda d: bool(d), lambda d: int(d),
        lambda d: d in {8, 16}, lambda d: str(d), lambda d: f'{d}',
    ):
        with pytest.raises(TypeError, match='only supports arithmetic'):
            use(sd_dyn)
    dyn_proxy = _DynamicArgProxy(IRObject('mode', value='same', is_constant=False))
    for use in (lambda p: p in {'valid', 'same'}, lambda p: str(p), lambda p: f'{p}'):
        with pytest.raises(TypeError, match='Dynamic non-integer argument'):
            use(dyn_proxy)

    # 1. Stale input tracks are refreshed before shape_fn and _track_dims
    class StaleAliasMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(8))

        def forward(self, dyn: torch.Tensor):
            a = F.relu(self.w)
            z = a + dyn
            return z, mock_half_1d(self.w)

    with tempfile.TemporaryDirectory() as tempdir:
        g = convert_model(StaleAliasMod(), {'dyn': mark_dynamic(torch.randn(8), [0])},
                          attr_savedir=tempdir, constant_folding=False)
    dyn_id = g.inputs()[0].dim_tracks[0].value_id
    assert not g.outputs()[1].dim_tracks[0].is_constant
    assert g.outputs()[1].dim_tracks[0].sym_expr == ('floordiv', f'#{dyn_id}', 2)

    # 2. iden_sym respects dynamic-input precedence regardless of input order (even when other dims are static)
    class OrderMergeMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor):
            return mock_merge_ab(self.w, x)

    with tempfile.TemporaryDirectory() as tempdir:
        g = convert_model(OrderMergeMod(), {'x': mark_dynamic(torch.randn(4, 8), [0])},
                          attr_savedir=tempdir, constant_folding=False)
    a_id = g.inputs()[0].dim_tracks[0].value_id
    assert g.outputs()[0].dim_tracks[0].sym_expr == ('mul', f'#{a_id}', 8)

    # 3. Output dim from static SymDim keeps dep on input track if input later becomes dynamic
    class LateDynamicMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor):
            d = mock_doubler(x)
            z = x + y
            return d, z

    with tempfile.TemporaryDirectory() as tempdir:
        g = convert_model(
            LateDynamicMod(),
            {'x': torch.randn(2, 4), 'y': mark_dynamic(torch.randn(2, 4), [1])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    assert not g.outputs()[0].dim_tracks[1].is_constant

    # 3b. Scalar tensors expose origin_shape=() / ndim=0 and accept empty shape specs
    class ScalarShapeFnMod(torch.nn.Module):
        def forward(self, s: torch.Tensor, v: torch.Tensor):
            return mock_from_scalar_ndim(s), mock_to_scalar(v)

    with tempfile.TemporaryDirectory() as tempdir:
        g = convert_model(
            ScalarShapeFnMod(),
            {'s': torch.tensor(3.0), 'v': mark_dynamic(torch.randn(4), [0])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    assert g.outputs()[0].dim_tracks[0].is_constant
    assert g.outputs()[1].dim_tracks[0].is_constant

    # 4. Dict kwargs and non-int elements inside dynamic containers
    class DictCfgMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, ref: torch.Tensor, stride: int):
            return mock_from_dict_cfg(x, {'ref': ref, 'stride': stride})

    with tempfile.TemporaryDirectory() as tempdir:
        g = convert_model(
            DictCfgMod(),
            {'x': torch.randn(4), 'ref': mark_dynamic(torch.randn(8), [0]), 'stride': 2},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    assert not g.outputs()[0].dim_tracks[0].is_constant

    class ListFlagMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, cfg: list):
            return mock_branch_on_list_flag(x, cfg)

    with tempfile.TemporaryDirectory() as tempdir, pytest.raises(TypeError, match='cannot be branched on'):
        convert_model(ListFlagMod(), {'x': torch.randn(4), 'cfg': [True, 2]},
                      attr_savedir=tempdir, constant_folding=False)

    # Dynamic whole-container list argument preserves dynamic tracking through shape_fn.
    class SizeListMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, size: list):
            return mock_from_size_list(x, size)

    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(SizeListMod(), {'x': torch.randn(4), 'size': [2, 3]},
                                 attr_savedir=tempdir, constant_folding=False)
    out = ir_graph.outputs()[0]
    assert not out.dim_tracks[0].is_constant
    assert ir_graph.inputs()[1].value_track.value_id in out.dim_tracks[0].deps

    # Branching on a dynamic non-int argument in shape_fn raises TypeError instead of baking traced value.
    class FlagBranchMod(torch.nn.Module):
        def forward(self, x: torch.Tensor, flag: bool):
            return mock_branch_on_flag(x, flag)

    with tempfile.TemporaryDirectory() as tempdir, pytest.raises(TypeError, match='cannot be branched on'):
        convert_model(FlagBranchMod(), {'x': torch.randn(4), 'flag': True},
                      attr_savedir=tempdir, constant_folding=False)


@replace_all_device_with('cpu')
def test_register_op_constant_anno_on_dynamic_dim_warns():
    from nnscaler import mark_dynamic
    from nnscaler.graph.parser.value_tracker import _logger as value_tracker_logger
    from ...utils import catch_log

    class FixedDimMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return mock_fixed_first_dim(x)

    with tempfile.TemporaryDirectory() as tempdir, catch_log(value_tracker_logger) as log_stream:
        convert_model(
            FixedDimMod(),
            {'x': mark_dynamic(torch.randn(4, 8), [0])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    assert 'is dynamic, but annotated with constant 4' in log_stream.getvalue()

    # Built-in ops (e.g. torch.diag) handle dynamic dims explicitly and should not trigger this warning.
    class DiagMod(torch.nn.Module):
        def forward(self, v: torch.Tensor):
            return torch.diag(v)

    with tempfile.TemporaryDirectory() as tempdir, catch_log(value_tracker_logger) as log_stream:
        convert_model(
            DiagMod(),
            {'v': mark_dynamic(torch.randn(3), [0])},
            attr_savedir=tempdir,
            constant_folding=False,
        )
    assert 'is dynamic, but annotated with constant' not in log_stream.getvalue()

def test_emit_context():
    from nnscaler.graph.parser.register import EmitContext, accepts_emit_context

    # concrete scale unit index: literals
    ctx = EmitContext(plan_devid=1, plan_ngpus=4, runtime_ngpus=8, scale_unit_index=1)
    assert not ctx.is_shared
    assert ctx.rank_offset_expr == '4'
    assert ctx.rank_expr == '5'
    assert ctx.ranks([0, 1]) == '[4, 5]'
    assert ctx.scale_unit_ranks == '[4, 5, 6, 7]'

    # shared code: runtime expressions
    ctx = EmitContext(plan_devid=1, plan_ngpus=4, runtime_ngpus=8)
    assert ctx.is_shared
    assert ctx.rank_offset_expr == 'self.scale_unit_index * 4'
    assert ctx.rank_expr == '(self.scale_unit_index * 4 + 1)'
    assert ctx.ranks(range(2)) == '[r + self.scale_unit_index * 4 for r in [0, 1]]'
    assert ctx.scale_unit_ranks == '[r + self.scale_unit_index * 4 for r in [0, 1, 2, 3]]'

    def legacy(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs): ...
    def ctx_style(node, args, kwargs, ctx): ...
    def var_args(node, args, kwargs, *rest): ...
    def legacy_extra(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs, extra=1): ...
    def legacy_defaults(node, args, kwargs, runtime_devid=0, plan_ndevs=1, runtime_ndevs=1): ...
    def ctx_extra(node, args, kwargs, ctx, extra=None): ...
    def bad(node, args, kwargs): ...
    class Rule:
        def emit(self, node, args, kwargs, ctx): ...
    class Unhashable:
        __hash__ = None
        def __call__(self, node, args, kwargs, ctx): ...
    assert not accepts_emit_context(legacy)
    assert not accepts_emit_context(legacy_extra)
    # anything that can take 4 arguments is EmitContext style
    assert accepts_emit_context(var_args)
    assert accepts_emit_context(legacy_defaults)
    assert accepts_emit_context(ctx_style)
    assert accepts_emit_context(ctx_extra)
    assert accepts_emit_context(Rule().emit)
    assert accepts_emit_context(Unhashable())
    with pytest.raises(TypeError, match='must accept'):
        accepts_emit_context(bad)
    with pytest.raises(TypeError, match='must accept'):
        nnscaler.register_op('*, * -> *', emit_fn=bad)(lambda x, y: x + y)


def customized_add(x, y):
    return x + y

def emit_customized_add(node, args, kwargs, runtime_devid, plan_ndevs, runtime_ndevs):
    kw_pairs = list()
    for key, val in kwargs.items():
        code = f'{key}={val}'
        kw_pairs.append(code)

    args = ", ".join(list(args) + kw_pairs)
    return f"torch.add({args})"

nnscaler.register_op('*, * -> *', emit_fn=emit_customized_add)(customized_add)


class ModelCustomizedAdd(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x, y):
        return customized_add(x, y)


@replace_all_device_with('cpu')
def test_customized_emit():
    model = ModelCustomizedAdd()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)
        add_node = ir_graph.nodes()[0]
        code = FuncEmission().emit_fnode(add_node, runtime_devid=0, plan_ndevs=1, runtime_ndevs=1)
        assert 'torch.add' in code[-1]


def mock_transform_rule_add(x: torch.Tensor, y: torch.Tensor, z: int):
    return x + y


def build_mock_transform_rules():
    itransform = [
        DimopSplit.D(0),
        DimopSplit.D(0),
    ]

    otransform = [
        DimopSplit.D(0),
    ]

    def modifier(kwargs, idx, dim, num, subnode_idx):
        updated_kwargs = dict(**kwargs)
        if idx == 0 and dim == 0:
            updated_kwargs['z'] = kwargs['z'] * (subnode_idx + 1)
        else:
            updated_kwargs['z'] = kwargs['z']
        return updated_kwargs

    return (TransformRule(itransform, otransform, modifier),)

nnscaler.register_op('*, * -> *', transform_rules=build_mock_transform_rules())(mock_transform_rule_add)


class MockModelTransformRule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10, bias=False)

    def forward(self, x, y):
        x1, y1 = self.fc(x), self.fc(y)
        z1 = mock_transform_rule_add(x1, y1, 10)
        x2, y2 = self.fc(x), self.fc(y)
        z2 = mock_transform_rule_add(x2, y2, 10)
        return z1 + z2


@replace_all_device_with('cpu')
def test_transform_rule():
    model = MockModelTransformRule()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)
        add_node0 = ir_graph.nodes()[2]
        add_node1 = ir_graph.nodes()[5]
        sub0, sub1 = ir_graph.partition(add_node0, add_node0.algorithm('dim'), idx=0, dim=0, num=2)
        assert sub0.kwargs['z'] == 10
        assert sub1.kwargs['z'] == 20

        sub2, sub3 = ir_graph.partition(add_node1, add_node1.algorithm('dim'), idx=0, dim=1, num=2)
        assert sub2.kwargs['z'] == 10
        assert sub3.kwargs['z'] == 10


class _DynViewRuntimeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x: torch.Tensor, h: int):
        x = self.fc(x)
        return mock_view_with_obj(x, h=h) + mock_view_with_rule(x, h=h)


class _DynCreatorRuntimeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(4))

    def forward(self, sz: tuple):
        return torch.ones(sz, device='cuda') * self.w


def _pas_dynamic_kwarg_runtime(graph, cfg):
    from nnscaler.policies import OpPlan, OpPartition, get_pas_ops

    for op in get_pas_ops(graph):
        if op.name in ('mock_view_with_obj', 'mock_view_with_rule', 'ones'):
            yield OpPlan(op, partition=OpPartition(input=0, dim=0))


def _worker_dynamic_kwarg_runtime(gen_dir: str):
    from nnscaler.parallel import ComputeConfig, parallelize

    nnscaler.init()
    torch.manual_seed(42)
    m1 = _DynViewRuntimeModel()
    ref1 = _DynViewRuntimeModel()
    ref1.load_state_dict(m1.state_dict())
    ref1.cuda()

    pm1 = parallelize(
        m1,
        {'x': torch.randn(40, 10), 'h': 4},
        _pas_dynamic_kwarg_runtime,
        ComputeConfig(plan_ngpus=2, runtime_ngpus=2),
        gen_savedir=f'{gen_dir}/view',
        load_module=True,
    )
    pm1.cuda()

    # Run with a different h (4 -> 8) and compare outputs, input grad, and parameter grads against eager.
    torch.manual_seed(123)
    x = torch.randn(40, 10, device='cuda', requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = pm1(x, 8)
    out_ref = ref1(x_ref, 8)
    assert out.shape == out_ref.shape == (8, 50)
    assert torch.allclose(out, out_ref, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    out_ref.sum().backward()
    pm1.sync_grad()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (n, p), (_, pr) in zip(pm1.named_parameters(), ref1.named_parameters()):
        assert torch.allclose(p.grad, pr.grad, atol=1e-5, rtol=1e-5), n

    # Non-divisible h must be rejected by exact_div at runtime.
    with pytest.raises(ValueError, match='not divisible'):
        pm1(x.detach(), 5)

    # Creator op with whole-container dynamic size tuple (`partition_size`).
    torch.manual_seed(42)
    m2 = _DynCreatorRuntimeModel()
    ref2 = _DynCreatorRuntimeModel()
    ref2.load_state_dict(m2.state_dict())
    ref2.cuda()

    pm2 = parallelize(
        m2,
        {'sz': (8, 4)},
        _pas_dynamic_kwarg_runtime,
        ComputeConfig(plan_ngpus=2, runtime_ngpus=2),
        gen_savedir=f'{gen_dir}/creator',
        load_module=True,
    )
    pm2.cuda()

    out2 = pm2((12, 4))
    out2_ref = ref2((12, 4))
    assert out2.shape == out2_ref.shape == (12, 4)
    assert torch.allclose(out2, out2_ref, atol=1e-5, rtol=1e-5)

    out2.sum().backward()
    out2_ref.sum().backward()
    pm2.sync_grad()
    pm2_w = next(pm2.parameters())
    assert torch.allclose(pm2_w.grad, ref2.w.grad, atol=1e-5, rtol=1e-5)

    # Non-divisible size dim must be rejected by partition_size at runtime.
    with pytest.raises(ValueError, match='not divisible'):
        pm2((5, 4))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
def test_register_partition_dynamic_kwarg_runtime_2gpu():
    from ...launch_torchrun import launch_torchrun

    with tempfile.TemporaryDirectory() as tempdir:
        launch_torchrun(2, _worker_dynamic_kwarg_runtime, tempdir)



def mock_select(x: torch.Tensor, selected_rows: torch.Tensor):
    return x[selected_rows, :]


def input_gen_fn(node):
    inputs = []
    row = None
    for i, t in enumerate(node.inputs()):
        if i == 1:
            inputs.append(torch.randint(low=0, high=row, size=t.shape, dtype=torch.int64, requires_grad=t.requires_grad))
        else:
            row = t.shape[0]
            inputs.append(torch.rand(t.shape, dtype=t.dtype, requires_grad=t.requires_grad))
    return tuple(inputs)

nnscaler.register_op('a^ b^, c^ -> c^ b^', input_gen_fn=input_gen_fn)(mock_select)


class MockModelSelect(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x, selected_rows):
        return mock_select(x, selected_rows)


@replace_all_device_with('cpu')
def test_input_gen_fn():
    model = MockModelSelect()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'selected_rows': torch.randint(0, 10, (5,), dtype=torch.int64)}, tempdir, False)
        select_node = ir_graph.nodes()[0]
        fn = CustomizedOps.kOpInputGen[select_node.signature]
        ret = mock_select(*fn(select_node))
        assert True


class MockModelKwargs(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        x, y = self.fc(x), self.fc(y)
        return mock_add(x=x, y=y)


# passed test
@replace_all_device_with('cpu')
def test_kw_args():
    model = MockModelKwargs()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)

        # test profiler.database
        for node, p_name in zip(ir_graph.nodes(), ['linear', 'linear', 'mock_add']):
            profile_name = get_func(node)[0].__qualname__
            assert profile_name == p_name, f'{profile_name} should be {p_name}'


def fake_add_xy(x: torch.Tensor, y: torch.Tensor):
    return x


@nnscaler.register_op('*, * -> *', fake_fn=fake_add_xy)
def add_xy(x: torch.Tensor, y: torch.Tensor):
    raise NotImplementedError("This function should not be called since it's replaced by fake_add_xy in tracing")


class FakeFnModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(10, 10)

    def forward(self, x, y):
        x, y = self.fc(x), self.fc(y)
        return add_xy(x, y)


@replace_all_device_with('cpu')
def test_register_fake_fn():
    model = FakeFnModel()
    with tempfile.TemporaryDirectory() as tempdir:
        ir_graph = convert_model(model, {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}, tempdir, False)

        # test profiler.database
        for node, p_name in zip(ir_graph.nodes(), ['linear', 'linear', 'add_xy']):
            profile_name = get_func(node)[0].__qualname__
            assert profile_name == p_name, f'{profile_name} should be {p_name}'


class BuiltinFunctionFakeFnModel(torch.nn.Module):
    def forward(self, x, y):
        return torch.add(x, y)


class BuiltinDescriptorFakeFnModel(torch.nn.Module):
    def forward(self, x, y):
        return torch.Tensor.add(x, y)


class TensorWithOverriddenAdd(torch.Tensor):
    def add(self, other):
        raise AssertionError("The overridden method should be replaced by the fake")


class BuiltinMethodFakeFnModel(torch.nn.Module):
    def forward(self, x, y):
        return x.add(y)


class BuiltinInplaceMethodFakeFnModel(torch.nn.Module):
    def forward(self, x, y):
        return x.add_(y)


class BuiltinBatchNormModel(torch.nn.Module):
    def forward(self, x, weight, bias, running_mean, running_var):
        return torch.batch_norm(
            x,
            weight,
            bias,
            running_mean,
            running_var,
            False,
            0.1,
            1e-5,
            False,
        )


class BuiltinLinearModel(torch.nn.Module):
    def forward(self, x, weight):
        return F.linear(x, weight)


def _remove_updated_op(signature):
    if not isinstance(signature, str):
        signature = get_full_qualified_name(signature)
    aliases = _get_torch_op_aliases(load_type(signature)) if signature.startswith('torch.') else (signature,)
    for alias in aliases:
        for registry in (
            CustomizedOps.kOpMap,
            CustomizedOps.kOpRuntime,
            CustomizedOps.kOpFakeRuntime,
            CustomizedOps.kOpCodeDef,
            CustomizedOps.kOpEmit,
            CustomizedOps.kOpInputGen,
        ):
            registry.pop(alias, None)


@pytest.mark.parametrize(
    ('runtime_fn', 'expected'),
    [
        (
            torch.add,
            {
                'torch.add',
                'torch.Tensor.add',
            },
        ),
        (
            torch.Tensor.add_,
            {
                'torch.Tensor.add_',
            },
        ),
        (
            F.linear,
            {'torch.nn.functional.linear', 'torch._C._nn.linear'},
        ),
        (
            torch.relu,
            {
                'torch.relu',
                'torch.Tensor.relu',
            },
        ),
    ],
)
def test_get_torch_op_aliases_from_runtime(runtime_fn, expected):
    aliases = _get_torch_op_aliases(runtime_fn)
    assert expected.issubset(aliases)
    assert len(aliases) == len(set(aliases))
    for alias in aliases:
        assert callable(load_type(alias))


@pytest.mark.parametrize('runtime_fn', [torch.add, torch.abs])
def test_get_torch_op_aliases_is_symmetric(runtime_fn):
    expected = set(_get_torch_op_aliases(runtime_fn))
    assert f'torch.Tensor.{runtime_fn.__name__}' in expected
    assert f'torch.Tensor.{runtime_fn.__name__}_' not in expected
    assert not any(alias.startswith('_operator.') for alias in expected)
    assert not any(
        alias.rsplit('.', 1)[-1].startswith('__') and alias.endswith('__')
        for alias in expected
    )
    assert set(_get_torch_op_aliases(getattr(torch.Tensor, runtime_fn.__name__))) == expected


@pytest.mark.parametrize('runtime_fn', [
    torch.Tensor.__add__,
    torch.Tensor.__pow__,
    torch.Tensor.dtype.__get__,
])
def test_tensor_dunder_update_is_rejected(runtime_fn):
    runtimes = dict(CustomizedOps.kOpRuntime)
    fakes = dict(CustomizedOps.kOpFakeRuntime)
    with pytest.raises(ValueError, match='[Dd]under'):
        nnscaler.update_op(runtime_fn, fake_fn=lambda x, y: x)
    assert CustomizedOps.kOpRuntime == runtimes
    assert CustomizedOps.kOpFakeRuntime == fakes

@pytest.mark.parametrize(
    ('public_fn', 'internal_signature'),
    [
        (torch.linalg.norm, 'torch._C._linalg.linalg_norm'),
        (torch.fft.fft, 'torch._C._fft.fft_fft'),
        (torch.special.gammaln, 'torch._C._special.special_gammaln'),
    ],
)
def test_get_torch_op_aliases_is_symmetric_with_internal_alias(public_fn, internal_signature):
    aliases = _get_torch_op_aliases(public_fn)
    assert aliases[0] == get_full_qualified_name(public_fn)
    expected = set(aliases)

    assert internal_signature in expected
    assert set(_get_torch_op_aliases(load_type(internal_signature))) == expected


def test_get_torch_op_aliases_does_not_match_functional_by_name():
    assert _get_torch_op_aliases(F.batch_norm) == ('torch.nn.functional.batch_norm',)
    assert 'torch.nn.functional.relu' not in _get_torch_op_aliases(torch.relu)


@replace_all_device_with('cpu')
def test_functional_fake_fn_does_not_override_same_name_torch_op():
    calls = []

    def fake_batch_norm(
        input,
        running_mean,
        running_var,
        weight=None,
        bias=None,
        training=False,
        momentum=0.1,
        eps=1e-5,
    ):
        calls.append(input)
        return input

    nnscaler.update_op(F.batch_norm, fake_fn=fake_batch_norm)
    try:
        traced = to_fx_graph(
            BuiltinBatchNormModel(),
            {
                'x': torch.randn(2, 3, 4, 4),
                'weight': torch.ones(3),
                'bias': torch.zeros(3),
                'running_mean': torch.zeros(3),
                'running_var': torch.ones(3),
            },
        )
    finally:
        _remove_updated_op(F.batch_norm)

    assert not calls
    node = next(node for node in traced.graph.nodes if node.op == 'call_function')
    assert node.target is torch.batch_norm


@replace_all_device_with('cpu')
def test_update_builtin_functional_alias_uses_fake_fn():
    calls = []

    def fake_linear(x, weight):
        calls.append((x, weight))
        return x

    nnscaler.update_op(F.linear, fake_fn=fake_linear)
    try:
        traced = to_fx_graph(
            BuiltinLinearModel(),
            {
                'x': torch.randn(2, 3),
                'weight': torch.randn(3, 3),
            },
        )
    finally:
        _remove_updated_op('torch.nn.functional.linear')

    assert len(calls) == 1
    node = next(node for node in traced.graph.nodes if node.op == 'call_function')
    assert node.target is F.linear


def test_get_torch_op_aliases_scans_runtime_namespaces(monkeypatch):
    monkeypatch.setattr(torch, 'nnscaler_test_add_alias', torch.add, raising=False)
    assert 'torch.nnscaler_test_add_alias' in _get_torch_op_aliases(torch.add)


def test_update_custom_op_does_not_expand_torch_aliases(monkeypatch):
    def unexpected_alias_lookup(runtime_fn):
        raise AssertionError("Custom operators must not use Torch alias discovery")

    monkeypatch.setitem(nnscaler.update_op.__globals__, '_get_torch_op_aliases', unexpected_alias_lookup)
    for runtime_fn in (mock_add, MockAGF, MockAGF.apply):
        assert nnscaler.update_op(runtime_fn) is runtime_fn
        assert get_full_qualified_name(runtime_fn) in CustomizedOps.kOpRuntime


def test_trace_rejects_stale_registered_location(monkeypatch):
    signature = f'{__name__}.mock_add'
    monkeypatch.setattr(__name__ + '.mock_add', torch.add)

    with pytest.raises(RuntimeError, match=f'Registered operator {signature} no longer resolves'):
        to_fx_graph(
            BuiltinFunctionFakeFnModel(),
            {'x': torch.randn(2, 3), 'y': torch.randn(2, 3)},
        )


@replace_all_device_with('cpu')
def test_update_builtin_function_fake_fn():
    calls = []

    def fake_add(x, y):
        calls.append((x, y))
        return x

    nnscaler.update_op(torch.add, fake_fn=fake_add)
    try:
        assert 'torch.add' not in CustomizedOps.kOpMap
        assert 'torch.add' not in CustomizedOps.kOpCodeDef
        assert CustomizedOps.kOpRuntime['torch.add'] is torch.add
        assert CustomizedOps.kOpFakeRuntime['torch.add'] is fake_add
        traced = to_fx_graph(
            BuiltinFunctionFakeFnModel(),
            {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)},
        )
    finally:
        _remove_updated_op('torch.add')

    node = next(node for node in traced.graph.nodes if node.op == 'call_function')
    assert len(calls) == 1
    assert node.target is torch.add


@replace_all_device_with('cpu')
def test_update_builtin_descriptor_fake_fn():
    calls = []

    def fake_add(x, y):
        calls.append((x, y))
        return x

    nnscaler.update_op(torch.Tensor.add, fake_fn=fake_add)
    try:
        traced = to_fx_graph(
            BuiltinDescriptorFakeFnModel(),
            {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)},
        )
    finally:
        _remove_updated_op('torch.Tensor.add')

    node = next(node for node in traced.graph.nodes if node.op == 'call_method')
    assert len(calls) == 1
    assert node.target == 'add'


@pytest.mark.parametrize('model,strategy,override', [
    (BuiltinDescriptorFakeFnModel, 'cuda_run_cpu_offload', False),
    (BuiltinDescriptorFakeFnModel, 'cuda_run_cpu_offload', True),
    (BuiltinMethodFakeFnModel, 'cpu', False),
])
def test_updated_method_fake_runs_on_cpu_inputs(model, strategy, override, monkeypatch):
    from nnscaler.flags import CompileFlag

    monkeypatch.setattr(CompileFlag, 'trace_strategy', strategy)
    devices = []
    def fake_add(x, y):
        devices.append((x.device.type, y.device.type))
        return torch.zeros_like(x)
    nnscaler.update_op(torch.Tensor.add, fake_fn=fake_add)
    try:
        x = torch.ones(3)
        if override:
            x = x.as_subclass(TensorWithOverriddenAdd)
        traced = to_fx_graph(model(), {'x': x, 'y': torch.ones(3)})
    finally:
        _remove_updated_op('torch.Tensor.add')
    assert devices == [('cpu', 'cpu')]
    assert any(node.op == 'call_method' and node.target == 'add' for node in traced.graph.nodes)


@replace_all_device_with('cpu')
def test_update_builtin_descriptor_passes_fake_to_overridden_method():
    calls = []

    def fake_add(x, y):
        calls.append((x, y))
        return x

    nnscaler.update_op(torch.Tensor.add, fake_fn=fake_add)
    try:
        traced = to_fx_graph(
            BuiltinDescriptorFakeFnModel(),
            {
                'x': torch.rand(10, 10).as_subclass(TensorWithOverriddenAdd),
                'y': torch.rand(10, 10),
            },
        )
    finally:
        _remove_updated_op('torch.Tensor.add')

    node = next(node for node in traced.graph.nodes if node.op == 'call_method')
    assert len(calls) == 1
    assert node.target == 'add'


@replace_all_device_with('cpu')
def test_update_builtin_method_fake_fn():
    calls = []

    def fake_add(x, y):
        calls.append((x, y))
        return x

    nnscaler.update_op(torch.Tensor.add, fake_fn=fake_add)
    try:
        traced = to_fx_graph(
            BuiltinMethodFakeFnModel(),
            {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)},
        )
    finally:
        _remove_updated_op('torch.Tensor.add')

    node = next(node for node in traced.graph.nodes if node.op == 'call_method')
    assert len(calls) == 1
    assert node.target == 'add'


@replace_all_device_with('cpu')
def test_update_builtin_inplace_method_fake_fn():
    calls = []

    def fake_add_(x, y):
        calls.append((x, y))
        return x

    nnscaler.update_op(torch.Tensor.add_, fake_fn=fake_add_)
    try:
        dummy_input = {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)}
        original_x = dummy_input['x'].clone()
        traced = to_fx_graph(BuiltinInplaceMethodFakeFnModel(), dummy_input)
        with tempfile.TemporaryDirectory() as tempdir:
            ir_graph = to_ir_graph(traced, dummy_input, tempdir, constant_folding=False)
    finally:
        _remove_updated_op('torch.Tensor.add_')

    node = next(node for node in traced.graph.nodes if node.op == 'call_method')
    assert len(calls) == 1
    assert torch.equal(dummy_input['x'], original_x)
    assert node.target == 'add_'
    assert ir_graph.nodes()[-1].signature == 'torch.Tensor.add_'


def test_update_op_preserves_existing_fields():
    def fake_add(x, y):
        return x

    def emit_add(*args, **kwargs):
        return 'updated_add'

    def generate_inputs(node):
        return []

    def create_add(*args, signature=None, **kwargs):
        return None

    nnscaler.update_op(torch.add, fake_fn=fake_add)
    nnscaler.update_op(
        torch.add,
        op_create_fn=create_add,
        code='def updated_add(): pass',
        emit_fn=emit_add,
        input_gen_fn=generate_inputs,
    )
    try:
        aliases = _get_torch_op_aliases(torch.add)
        for alias in aliases:
            assert CustomizedOps.kOpMap[alias] is create_add
            assert callable(CustomizedOps.kOpRuntime[alias])
            assert CustomizedOps.kOpFakeRuntime[alias] is fake_add
            assert CustomizedOps.kOpCodeDef[alias] == 'def updated_add(): pass'
            assert CustomizedOps.kOpEmit[alias] is emit_add
            assert CustomizedOps.kOpInputGen[alias] is generate_inputs
        assert CustomizedOps.kOpMap['torch.add'] is create_add
        assert CustomizedOps.kOpRuntime['torch.add'] is torch.add
        assert CustomizedOps.kOpFakeRuntime['torch.add'] is fake_add
        assert CustomizedOps.kOpCodeDef['torch.add'] == 'def updated_add(): pass'
        assert CustomizedOps.kOpEmit['torch.add'] is emit_add
        assert CustomizedOps.kOpInputGen['torch.add'] is generate_inputs
        assert SignFx2Op.map('torch.add').func is create_add
    finally:
        _remove_updated_op('torch.add')


def test_update_op_clears_optional_fields():
    def fake_add(x, y):
        return x

    def emit_add(*args, **kwargs):
        return 'updated_add'

    def generate_inputs(node):
        return []

    def create_add(*args, signature=None, **kwargs):
        return None

    nnscaler.update_op(
        torch.add,
        op_create_fn=create_add,
        code='def updated_add(): pass',
        fake_fn=fake_add,
        emit_fn=emit_add,
        input_gen_fn=generate_inputs,
    )
    nnscaler.update_op(
        torch.add,
        op_create_fn=None,
        code=None,
        fake_fn=None,
        emit_fn=None,
        input_gen_fn=None,
    )
    try:
        aliases = _get_torch_op_aliases(torch.add)
        assert all(alias not in CustomizedOps.kOpMap for alias in aliases)
        assert all(alias not in CustomizedOps.kOpCodeDef for alias in aliases)
        assert all(alias not in CustomizedOps.kOpFakeRuntime for alias in aliases)
        assert all(alias not in CustomizedOps.kOpEmit for alias in aliases)
        assert all(alias not in CustomizedOps.kOpInputGen for alias in aliases)
    finally:
        _remove_updated_op('torch.add')


@replace_all_device_with('cpu')
def test_update_builtin_input_gen_fn_used_by_profiler():
    class InputGenCalled(Exception):
        pass

    calls = []

    def generate_inputs(node):
        calls.append(node)
        raise InputGenCalled

    nnscaler.update_op(torch.add, input_gen_fn=generate_inputs)
    try:
        with tempfile.TemporaryDirectory() as tempdir:
            ir_graph = convert_model(
                BuiltinFunctionFakeFnModel(),
                {'x': torch.rand(10, 10), 'y': torch.rand(10, 10)},
                tempdir,
                False,
            )
        node = ir_graph.nodes()[0]
        func, shapes, dtypes, requires_grads, values, kwargs = get_func(node)
        with pytest.raises(InputGenCalled):
            profile(node, func, shapes, dtypes, requires_grads, values, **kwargs)
    finally:
        _remove_updated_op('torch.add')

    assert calls == [node]


def test_update_customized_op_by_runtime_fn():
    signature = 'tests.graph.parser.test_register.add_xy'
    original_fake_fn = CustomizedOps.kOpFakeRuntime[signature]

    def updated_fake_add(x, y):
        return y

    nnscaler.update_op(add_xy, fake_fn=updated_fake_add)
    try:
        assert CustomizedOps.kOpRuntime[signature] is add_xy
        assert CustomizedOps.kOpFakeRuntime[signature] is updated_fake_add
    finally:
        CustomizedOps.kOpFakeRuntime[signature] = original_fake_fn


def test_update_customized_op_cannot_remove_op_create_fn():
    signature = get_full_qualified_name(add_xy)
    original_op_create_fn = CustomizedOps.kOpMap[signature]

    with pytest.raises(ValueError, match='has no existing tracer leaf or system op creator to fall back to'):
        nnscaler.update_op(add_xy, op_create_fn=None)

    assert CustomizedOps.kOpMap[signature] is original_op_create_fn


def test_update_existing_leaf_can_remove_op_create_fn():
    def create_batch_norm(*args, signature=None, **kwargs):
        return None

    signature = get_full_qualified_name(F.batch_norm)
    nnscaler.update_op(F.batch_norm, op_create_fn=create_batch_norm)
    try:
        assert CustomizedOps.kOpMap[signature] is create_batch_norm
        nnscaler.update_op(F.batch_norm, op_create_fn=None)
        assert signature not in CustomizedOps.kOpMap
    finally:
        _remove_updated_op(F.batch_norm)


@pytest.mark.parametrize('runtime_fn', [UnregisteredAGF, UnregisteredAGF.apply])
def test_update_unregistered_autograd_leaf(runtime_fn):
    def create_autograd_op(*args, signature=None, **kwargs):
        return None

    signature = get_full_qualified_name(UnregisteredAGF)
    nnscaler.update_op(runtime_fn, op_create_fn=create_autograd_op)
    try:
        assert CustomizedOps.kOpMap[signature] is create_autograd_op
        registered_runtime = CustomizedOps.kOpRuntime[signature]
        assert registered_runtime.__self__ is UnregisteredAGF
        assert registered_runtime.__name__ == 'apply'
    finally:
        _remove_updated_op(signature)


@pytest.mark.parametrize('runtime_fn', [UnregisteredAGF, UnregisteredAGF.apply])
def test_update_autograd_leaf_rejects_fake_fn(runtime_fn):
    with pytest.raises(ValueError, match='Autograd function cannot have fake runtime function'):
        nnscaler.update_op(runtime_fn, fake_fn=lambda x: x)


def unregistered_op(x):
    return x


def test_update_non_leaf_unregistered_op_raises():
    def create_unregistered_op(*args, signature=None, **kwargs):
        return None

    signature = get_full_qualified_name(unregistered_op)
    with pytest.raises(KeyError, match='is neither an existing tracer leaf nor a registered operator'):
        nnscaler.update_op(
            unregistered_op,
            op_create_fn=create_unregistered_op,
            code='def unregistered_op(x): return x',
        )

    for registry in (
        CustomizedOps.kOpMap,
        CustomizedOps.kOpRuntime,
        CustomizedOps.kOpFakeRuntime,
        CustomizedOps.kOpCodeDef,
        CustomizedOps.kOpEmit,
        CustomizedOps.kOpInputGen,
    ):
        assert signature not in registry


def test_update_unwrapped_torch_override_raises():
    with pytest.raises(KeyError, match='is neither an existing tracer leaf nor a registered operator'):
        nnscaler.update_op(torch.linalg.norm, fake_fn=lambda x: x)
