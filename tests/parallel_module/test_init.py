#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import logging
import tempfile
import sys
from unittest.mock import patch
import pytest

import torch

import nnscaler
from nnscaler.parallel import _load_parallel_module_class, parallelize, ComputeConfig, ParamInitStrategy
from nnscaler.utils import get_member_by_name
from nnscaler.graph.tracer.trace_strategy import MetaStrategy

from ..launch_torchrun import launch_torchrun
from .common import CubeLinear, init_distributed, init_random
from ..utils import new_empty, replace_all_device_with, mock_dist, mock_cube_env, clear_dir_on_rank0

class MyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 5)

    def forward(self, x):
        return self.linear(x)


class LocalInitModule(MyModule):
    def __init__(self):
        super().__init__()
        self.register_buffer('scalar', torch.tensor(0.5), persistent=False)
        self.register_buffer('transposed', torch.arange(20.0).reshape(4, 5).t())

    def forward(self, x):
        return self.linear(x) + self.scalar + self.transposed.sum()


class ShardInitModule(LocalInitModule):
    @staticmethod
    def __shard__init__(attr_meta_map):
        return {
            name: torch.full(meta.sub_shape, 0.25, dtype=meta.dtype)
            for name, meta in attr_meta_map.items()
        }


class DefaultDtypeInitModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            self.weight = torch.nn.Parameter(torch.full((4,), 1.00000001))
        finally:
            torch.set_default_dtype(previous)

    def forward(self, x):
        return x * self.weight


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_capture_constructor_default_dtype(tmp_path):
    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        generated = parallelize(
            DefaultDtypeInitModule, {'x': torch.ones(4, dtype=torch.float64)}, 'dp',
            ComputeConfig(1, 1, param_init_strategy='shard', trace_strategy='cpu'),
            gen_savedir=tmp_path,
        )
        module = generated(build_buckets=False)
    for attr, meta in module.fullmap.items():
        actual = getattr(module, attr)
        assert actual.dtype == torch.float64
        assert torch.equal(actual, torch.full(meta.sub_shape, 1.00000001, dtype=torch.float64))


def test_param_init_config():
    assert nnscaler.ParamInitStrategy is ParamInitStrategy
    config = ComputeConfig(1, 1)
    assert config.param_init_strategy == ParamInitStrategy.FILE
    assert config.param_init_seed == 1234
    for seed in (0, 2 ** 32 - 1):
        assert ComputeConfig(1, 1, param_init_seed=seed).param_init_seed == seed

    configs = {strategy: ComputeConfig(1, 1, param_init_strategy=strategy)
               for strategy in ('file', 'full', 'shard')}
    assert configs['full'].graph_config == configs['shard'].graph_config
    assert configs['file'].graph_config != configs['full'].graph_config
    for strategy, config in configs.items():
        assert config.param_init_strategy == strategy
        assert config.graph_config != ComputeConfig(
            1, 1, param_init_strategy=strategy, param_init_seed=77,
        ).graph_config


@pytest.mark.parametrize('field,value', [
    ('param_init_strategy', value)
    for value in (False, True, -1, 0, 1, 2, 1.0, None, '1', 'invalid', 'fullmodel', [], {},
                  'model', 'capture', 'custom')
] + [
    ('param_init_seed', value) for value in (True, -1, 2 ** 32, 1.0, 1.5, '1234', None)
])
def test_param_init_config_invalid(field, value):
    with pytest.raises(ValueError, match=field):
        ComputeConfig(1, 1, **{field: value})


@pytest.mark.parametrize('callback', [
    lambda self, attr_meta_map: {},
    staticmethod(lambda attr_meta_map, extra: {}),
    staticmethod(lambda attr_meta_map, *, extra: {}),
    staticmethod(lambda *, attr_meta_map: {}),
    staticmethod(lambda **kwargs: {}),
    staticmethod(lambda: {}),
    staticmethod(None),
    None,
])
@pytest.mark.parametrize('source_instance', [False, True])
def test_shard_init_invalid_callback(tmp_path, callback, source_instance):
    source = ShardInitModule() if source_instance else ShardInitModule
    with patch.object(ShardInitModule, '__shard__init__', callback):
        with pytest.raises(ValueError, match='__shard__init__'):
            parallelize(
                source, {'x': torch.ones(2, 4)}, 'dp',
                ComputeConfig(1, 1, param_init_strategy='shard'),
                gen_savedir=tmp_path, load_module=False,
            )


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('wrap', [
    lambda fn: staticmethod(lambda attrs, /: fn(attrs)),
    lambda fn: staticmethod(lambda attrs, extra=None: fn(attrs)),
    lambda fn: staticmethod(lambda attrs, *, extra=None: fn(attrs)),
    lambda fn: staticmethod(lambda attrs, **kwargs: fn(attrs)),
    lambda fn: staticmethod(lambda *args, **kwargs: fn(*args, **kwargs)),
    lambda fn: classmethod(lambda cls, attrs, extra=None: fn(attrs, cls)),
], ids=['positional-only', 'optional-positional', 'optional-keyword', 'kwargs', 'variadic', 'classmethod'])
def test_shard_init_accepts_single_argument_call(tmp_path, wrap):
    calls = []

    def initialize(attrs, cls=ShardInitModule):
        assert cls is ShardInitModule
        calls.append(dict(attrs))
        return {name: torch.full(meta.sub_shape, 0.75, dtype=meta.dtype)
                for name, meta in attrs.items()}

    with patch.object(ShardInitModule, '__shard__init__', wrap(initialize)), \
            mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        generated = parallelize(
            ShardInitModule, {'x': torch.ones(2, 4)}, 'dp',
            ComputeConfig(1, 1, param_init_strategy='shard', trace_strategy='cpu'),
            gen_savedir=tmp_path,
        )
        module = generated(build_buckets=False)
    assert calls == [module.fullmap]
    for name, meta in module.fullmap.items():
        assert torch.equal(getattr(module, name), torch.full(meta.sub_shape, 0.75, dtype=meta.dtype))


@patch('torch.cuda.is_available', lambda: False)
@pytest.mark.parametrize('strategy', ['full', 'shard'])
@pytest.mark.parametrize('module_class', [LocalInitModule, ShardInitModule])
@pytest.mark.parametrize('source_instance', [False, True])
@replace_all_device_with('cpu', force=True)
def test_param_init_callback_attachment(tmp_path, strategy, module_class, source_instance):
    """Test that the parameter initialization callback is correctly attached to the generated module."""
    source = module_class() if source_instance else module_class
    has_hook = strategy == 'shard' and module_class is ShardInitModule
    uses_hook = has_hook and not source_instance
    config = ComputeConfig(1, 1, param_init_strategy=strategy, trace_strategy='cpu')
    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        model_or_class = parallelize(
            source, {'x': torch.ones(2, 4)}, 'dp', config,
            gen_savedir=tmp_path, build_module_buckets=False,
            instance_name=f'{strategy}_{source_instance}',
        )
        generated = type(model_or_class) if source_instance else model_or_class
        assert (generated._shard_init_fn is None) == (not has_hook)
        assert (generated._init_module_fn is None) == has_hook
        assert callable(generated._shard_init_fn if has_hook else generated._init_module_fn)
        if uses_hook:
            with patch.object(module_class, '__init__', side_effect=AssertionError('full constructor')):
                model = generated(build_buckets=False)
            for name, meta in model.fullmap.items():
                expected = torch.full(meta.sub_shape, 0.25, dtype=meta.dtype)
                assert torch.equal(getattr(model, name), expected)
        else:
            model = model_or_class if source_instance else generated(build_buckets=False)
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
        if source_instance:
            tensors = dict(list(source.named_parameters()) + list(source.named_buffers()))
            for name, meta in model_or_class.fullmap.items():
                assert torch.equal(getattr(model_or_class, name), tensors[meta.orig_name][meta.slicers])
        assert not list(tmp_path.rglob('fullmodel.pt*'))
        assert bool(list(tmp_path.rglob('npbuffer.pt'))) == (strategy == 'full')


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_meta_module_shard_init(tmp_path):
    """With shard + trace_strategy='meta', the class is captured and compilation never materializes the model."""
    config = ComputeConfig(1, 1, param_init_strategy='shard', trace_strategy='meta')
    traced_devices = []
    orig_place_model = MetaStrategy.place_model

    def record_place_model(self, model):
        traced_devices.extend(t.device for t in list(model.parameters()) + list(model.buffers()))
        return orig_place_model(self, model)

    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'), \
            patch.object(MetaStrategy, 'place_model', record_place_model):
        generated = parallelize(
            LocalInitModule, {'x': torch.ones(2, 4)}, 'dp', config,
            gen_savedir=tmp_path, build_module_buckets=False,
        )
        model = generated(build_buckets=False)
    # the traced module (captured constructor) only holds meta tensors
    assert traced_devices and all(device.type == 'meta' for device in traced_devices)
    reference = LocalInitModule()
    for name, meta in model.fullmap.items():
        actual = getattr(model, name)
        assert not actual.is_meta and torch.isfinite(actual).all()
        if meta.orig_name in ('scalar', 'transposed'):
            assert torch.equal(actual, get_member_by_name(reference, meta.orig_name)[meta.slicers])
    assert not list(tmp_path.rglob('fullmodel.pt*'))
    assert not list(tmp_path.rglob('npbuffer.pt'))


_EXTERNAL_TABLE = torch.arange(4.0)   # created outside any constructor capture


class DataDependentInitModule(LocalInitModule):
    def __init__(self):
        super().__init__()
        # a tensor that already exists stays real under DeferredInitialization: the module mixes meta and cpu
        self.register_buffer('table', _EXTERNAL_TABLE)

    def forward(self, x):
        # reads a buffer value: with a captured constructor the replay materializes `transposed`
        count = int((self.transposed > 10).sum().item())
        return self.linear(x).sum() * count + self.scalar + self.table.sum()




@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_meta_module_replays_parameters_from_capture(tmp_path, caplog):
    config = ComputeConfig(1, 1, param_init_strategy='shard', trace_strategy='meta:cpu')
    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'), \
            caplog.at_level(logging.WARNING, logger='nnscaler.graph.tracer.trace_strategy'):
        generated = parallelize(
            DataDependentInitModule, {'x': torch.ones(2, 4)}, 'dp', config,
            gen_savedir=tmp_path, build_module_buckets=False,
        )
        model = generated(build_buckets=False)
    # `.item()` on the captured buffer was replayed from the materialized value, not rejected
    assert "`item` needs tensor data" in caplog.text
    expected = DataDependentInitModule()
    for name, meta in model.fullmap.items():
        if meta.orig_name in ('transposed', 'table'):
            assert torch.equal(getattr(model, name), getattr(expected, meta.orig_name)[meta.slicers])


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('param_init_strategy, trace_strategy', [('shard', 'meta'), ('shard', 'cpu')])
def test_meta_instance_is_rejected(tmp_path, param_init_strategy, trace_strategy):
    """A meta module only comes from a captured class; a supplied meta instance has no weight values."""
    # `to_empty` keeps meta allocations under the test device replacement, unlike a `torch.device('meta')` context
    source = LocalInitModule().to_empty(device='meta')
    config = ComputeConfig(1, 1, param_init_strategy=param_init_strategy, trace_strategy=trace_strategy)
    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'), \
            pytest.raises(RuntimeError, match='Code generation failed') as exc_info:
        parallelize(source, {'x': torch.ones(2, 4)}, 'dp', config, gen_savedir=tmp_path, load_module=False)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert 'module class' in str(exc_info.value.__cause__)


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_param_init_strategy_reload(tmp_path):
    graph_mtime = None
    for strategy in ('full', 'shard', 'full'):
        config = ComputeConfig(1, 1, param_init_strategy=strategy, trace_strategy='cpu')
        with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
                patch('torch.distributed.broadcast_object_list'):
            generated = parallelize(
                ShardInitModule, {'x': torch.ones(2, 4)}, 'dp', config,
                gen_savedir=tmp_path, instance_name='strategy_reload', reuse='moo',
            )
            try:
                assert (generated._init_module_fn is None) == (strategy == 'shard')
                assert (generated._shard_init_fn is None) == (strategy != 'shard')
                module = generated(build_buckets=False)
                assert module.compute_config.param_init_strategy == strategy
                current_mtime = (module.module_dir / 'graph.ckp').stat().st_mtime_ns
                # reuse graph when full->shard transition occurs
                # but can't reuse the graph when shard->full transition occurs
                # because full needs extra npbuffer.pt file.
                if graph_mtime is not None:
                    assert (current_mtime == graph_mtime) == (strategy == 'shard')
                graph_mtime = current_mtime
                assert not list(module.module_dir.glob('fullmodel.pt*'))
                assert (module.module_dir / 'npbuffer.pt').exists() == (strategy == 'full')
                if strategy == 'shard':
                    for name, meta in module.fullmap.items():
                        assert torch.equal(getattr(module, name), torch.full(meta.sub_shape, 0.25, dtype=meta.dtype))
            finally:
                # MOO cannot replace loaded code; emulate a fresh process for the next strategy.
                sys.modules.pop(generated.__module__)


def _local_init_worker(tmp_path):
    nnscaler.init()
    # test paralle module always use the weights from the original module if provided
    for strategy in ('full', 'shard'):
        torch.manual_seed(1234)
        original = LocalInitModule().eval()
        expected = {
            name: tensor.detach().to(torch.bfloat16).clone()
            for name, tensor in list(original.named_parameters()) + list(original.named_buffers())
        }
        config = ComputeConfig(1, 2, param_init_strategy=strategy, param_init_seed=4321)
        sample = {'x': torch.ones(2, 4, dtype=torch.bfloat16)}
        model = parallelize(
            original, sample, 'dp', config,
            gen_savedir=tmp_path, instance_name=f'instance{strategy}',
            module_dtype=torch.bfloat16,
        )
        assert not model.training
        for attr, meta in model.fullmap.items():
            assert torch.equal(getattr(model, attr).cpu(), expected[meta.orig_name][meta.slicers])
        assert not list(model.module_dir.glob('fullmodel.pt*'))

    # Fresh initialization needs a source; resume only needs the saved buffers.
    parallelize(
        LocalInitModule, {'x': torch.ones(2, 4)}, 'dp',
        ComputeConfig(1, 2, param_init_strategy='full'),
        gen_savedir=tmp_path, instance_name='direct', load_module=False,
    )
    generated = _load_parallel_module_class(LocalInitModule, gen_savedir=tmp_path, instance_name='direct')
    with pytest.raises(RuntimeError, match='Independent initialization requires parallelize'):
        generated()
    with patch.object(LocalInitModule, '__init__', side_effect=AssertionError('resume constructed source')):
        resumed = generated(init_params=False)
    assert resumed.non_presistent_buffers_inited
    torch.manual_seed(1234)
    source = LocalInitModule()
    model = generated(init_module=source)
    assert model.non_presistent_buffers_inited
    assert all(tensor.item() == 0.5 for tensor in model.get_non_persistent_buffers().values())
    resumed = generated(init_params=False, init_module=source)
    assert resumed.non_presistent_buffers_inited
    missing_source = LocalInitModule()
    del missing_source.transposed
    with pytest.raises(AttributeError, match='transposed'):
        generated(init_module=missing_source)

    torch.distributed.barrier()
    if torch.distributed.get_rank() == 0:
        (model.module_dir / 'npbuffer.pt').unlink()
    torch.distributed.barrier()
    with pytest.raises(FileNotFoundError, match='npbuffer.pt'):
        generated(init_module=source, build_buckets=False)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two GPUs')
def test_local_init_instance(tmp_path):
    launch_torchrun(2, _local_init_worker, tmp_path)


def _init_params_worker():
    init_distributed()
    with tempfile.TemporaryDirectory() as tempdir:
        cube_module = parallelize(
            MyModule,
            {'x': torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])},
            'tp',
            ComputeConfig(1, 1),
            gen_savedir=tempdir,
            reuse='match',
        )
        module1 = cube_module()
        module2 = cube_module()
        module3 = cube_module(init_params=False)
        assert module1.rank == 0
        assert module2.rank == 0
        assert module3.rank == 0

        for p1, p2 in zip(module1.parameters(), module2.parameters()):
            assert torch.equal(p1, p2)

        for p1, p3 in zip(module1.parameters(), module3.parameters()):
            assert not torch.equal(p1, p3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='lack of gpu devices')
def test_init_params():
    launch_torchrun(1, _init_params_worker)


class MyModule2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = CubeLinear(4, 4, bias=True)

    def forward(self, x):
        return self.linear(x)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('model_class,tp', [(MyModule2, True), (MyModule, False)])
def test_empty_weights(model_class, tp):
    # MyModule2 uses CubeLinear, so tp works
    # MyModule uses torch.nn.Linear, so tp doesn't work
    instance_name = f'm_{tp}'
    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            model_class,
            {'x': torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])},
            'tp',
            ComputeConfig(2, 8, use_zero=True, zero_ngroups=2),
            gen_savedir=tempdir,
            reuse='match',
            load_module=False,
            instance_name=instance_name,
        )
        for i in range(8):
            module_class = _load_parallel_module_class(model_class, gen_savedir=tempdir, instance_name=instance_name, rank=i)
            m = new_empty(module_class)
            assert m.rank == i
            for p in m.parameters():
                assert p.device == torch.device('meta')
            for r in m.reducers:
                if tp:
                    assert r.ranks == ((0, 2, 4, 6) if i in (0, 2, 4, 6) else (1, 3, 5, 7))
                else:
                    assert r.ranks == (0, 1, 2, 3, 4, 5, 6, 7)
                assert len(r.buckets) == 1
                assert r.zero
                assert r.zero_ngroups == 2
                for b in r.buckets:
                    assert b._contiguous_grads.device == torch.device('meta')
                    assert b._contiguous_params.device == torch.device('meta')


class MyModule3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = CubeLinear(8, 8, bias=True)

    def forward(self, x):
        x = self.linear(x)
        return torch.sum(x)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('async_op', [True, False])
def test_async_reducer(async_op):
    instance_name = f'm_{async_op}'
    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            MyModule3,
            {'x': torch.randn(8, 8)},
            'dp',
            ComputeConfig(1, 2, use_zero=True, zero_ngroups=2, use_end2end=True,
                          use_async_reducer=async_op,
                          # 1e-6to make sure one parameter per bucket
                          reducer_bucket_cap_mb=1e-6 if async_op else 0
            ),
            gen_savedir=tempdir,
            reuse='match',
            load_module=False,
            instance_name=instance_name,
        )
        for i in range(2):
            module_class = _load_parallel_module_class(MyModule3, gen_savedir=tempdir, instance_name=instance_name, rank=i)
            m = new_empty(module_class, device='cpu')
            assert m.rank == i
            assert m.runtime_version == nnscaler.__version__
            assert len(m.reducers) == 1
            assert m.reducers[0]._async == async_op
            if async_op:
                assert len(m.reducers[0].buckets) == 2
            else:
                assert len(m.reducers[0].buckets) == 1


class MyModule4(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w0 = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        self.b0 = torch.nn.Parameter(torch.randn(8, dtype=torch.float32))

        self.w1 = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float16))
        self.b1 = torch.nn.Parameter(torch.randn(8, dtype=torch.float16))

        self.w2 = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        self.b2 = torch.nn.Parameter(torch.randn(8, dtype=torch.float16))

    def forward(self, x: torch.Tensor):
        x = self.w0 @ x + self.b0
        x = x.half()
        x = self.w1 @ x + self.b1
        x = self.w2 @ x.float()
        x = x.half() + self.b2
        return torch.sum(x).float()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('async_op', [True, False])
def test_reducer_mixed_precision(async_op):
    instance_name = f'm_{async_op}'
    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            MyModule4,
            {'x': torch.randn(8, 8)},
            'tp',
            ComputeConfig(2, 4, use_end2end=True,
                          use_async_reducer=async_op,
                          # a big number to make sure all parameters in one bucket
                          reducer_bucket_cap_mb=100
            ),
            gen_savedir=tempdir,
            reuse='match',
            load_module=False,
            instance_name=instance_name,
        )
        for i in range(4):
            module_class = _load_parallel_module_class(MyModule4, gen_savedir=tempdir, instance_name=instance_name, rank=i)
            m = new_empty(module_class, device='cpu')
            assert m.rank == i
            assert m.runtime_version == nnscaler.__version__
            # (intra-group + inter-group) * (float16 + float32)
            # totally 4 reducers
            assert len(m.reducers) == 4
            assert m.reducers[0]._async == async_op
