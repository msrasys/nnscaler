# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nnscaler.cli.mixed_module import ModuleParallelizeConfigAdapter
from nnscaler.cli.serialization import Checkpointer
from nnscaler.cli.trainer import Trainer
from nnscaler.cli.trainer_args import CheckpointConfig
from nnscaler.graph.parser import FxModuleParser
from nnscaler.parallel import (
    ComputeConfig, ReuseType, _FORWARD_ARGS_DUMP_FILE, _GRAPH_DUMP_FILE,
    _prepare_and_check_reusable, parallelize,
)
from nnscaler.runtime.module import ParallelModule
from tests.utils import mock_cube_env, mock_dist, raises_with_cause, replace_all_device_with


class ResumeNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2., 3.]))
        self.register_buffer('bias', torch.tensor([4., 5.]))
        self.register_buffer('offset', torch.tensor([6., 7.]), persistent=False)

    def forward(self, x):
        return self.weight * x + self.bias + self.offset


@pytest.mark.parametrize('keep_index', [True, False])
@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_resume_only_file_package(tmp_path, keep_index):
    cfg = ComputeConfig(1, 1, trace_strategy='cpu')
    x = torch.tensor([3., 2.])
    kwargs = dict(gen_savedir=tmp_path, instance_name=f'resume_only_{keep_index}', reuse='match')

    def load(model=ResumeNet, **opts):
        return parallelize(model, {'x': x}, 'dp', cfg, **kwargs, **opts)

    load(load_module=False)
    folder = next(tmp_path.rglob(ParallelModule.COMPUTE_CONFIG_FILE)).parent
    (folder / FxModuleParser.ATTR_CONTENT_FILE_0).unlink()
    if not keep_index:
        (folder / FxModuleParser.ATTR_CONTENT_INDEX_FILE).unlink()
    before = {p: p.stat().st_mtime_ns for p in folder.iterdir() if p.is_file()}

    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        for options in ({}, {'load_module': False, 'allow_missing_init_weights': True}):
            with raises_with_cause(RuntimeError, match='existing files do not match'):
                load(**options)
        with raises_with_cause(RuntimeError, match='existing files do not match'):
            load(ResumeNet(), allow_missing_init_weights=True)

        cls = load(allow_missing_init_weights=True)
        with pytest.raises(RuntimeError, match='fullmodel.pt.0'):
            cls(build_buckets=False)
        restored = cls(init_params=False, build_buckets=False)
        with pytest.raises(RuntimeError, match='bias'):
            restored.load_merged_state_dict({'weight': torch.tensor([10., 11.])}, strict=True)
        restored.load_merged_state_dict({'weight': torch.tensor([10., 11.]), 'bias': torch.tensor([7., 8.])})
        torch.testing.assert_close(restored(x), torch.tensor([43., 37.]))
    assert {p: p.stat().st_mtime_ns for p in folder.iterdir() if p.is_file()} == before


@pytest.mark.parametrize('missing', [
    'gencode0.py', _GRAPH_DUMP_FILE, _FORWARD_ARGS_DUMP_FILE,
    FxModuleParser.NON_PERSISTENT_BUFFER_FILE, FxModuleParser.ATTR_MAP_FILE,
    ParallelModule.ATTR_META_MERGED_FILE, ParallelModule.ORIGIN_MODULE_METADATA_FILE,
    ParallelModule.COMPUTE_CONFIG_FILE, 'partial-trim',
])
def test_resume_requires_remaining_package(tmp_path, missing):
    cfg = ComputeConfig(1, 1)
    folder, _ = _prepare_and_check_reusable(tmp_path, ResumeNet, cfg)
    ComputeConfig.safe_dump_to_file(cfg, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    for name in ('gencode0.py', _GRAPH_DUMP_FILE, _FORWARD_ARGS_DUMP_FILE,
                 FxModuleParser.NON_PERSISTENT_BUFFER_FILE, FxModuleParser.ATTR_MAP_FILE,
                 ParallelModule.ATTR_META_MERGED_FILE, ParallelModule.ORIGIN_MODULE_METADATA_FILE):
        (folder / name).touch()
    assert _prepare_and_check_reusable(
        tmp_path, ResumeNet, cfg, reuse=ReuseType.MOO, allow_missing_init_weights=True,
    )[1]
    if missing == 'partial-trim':
        (folder / 'fullmodel.pt.1').touch()
    else:
        (folder / missing).unlink()
    with pytest.raises(RuntimeError, match='existing files do not match'):
        _prepare_and_check_reusable(tmp_path, ResumeNet, cfg, allow_missing_init_weights=True)


@pytest.mark.parametrize('resume, exists, compile_only, init_params', [
    (None, False, False, True), ('last', False, False, True),
    ('best', True, False, False), ('last', True, False, False),
    ('last', True, True, True),
])
def test_only_selected_checkpoint_skips_initialization(tmp_path, resume, exists, compile_only, init_params):
    if exists:
        (tmp_path / resume).mkdir()
    config = CheckpointConfig(save_dir=str(tmp_path), resume_from=resume, no_save=True)
    trainer = object.__new__(Trainer)
    trainer.train_args = SimpleNamespace(
        init_env=lambda _: None, create_checkpointer=lambda: None, dummy_input={},
        compile_mode=compile_only, checkpoint=config, debug=SimpleNamespace(param_init_check=False),
        should_delay_bucket_building=lambda: False, tracing_from_weights='pretrain.ckpt',
    )
    with patch('nnscaler.cli.trainer.is_running_distributed', return_value=False), \
            patch('nnscaler.cli.trainer.parallelize_model', side_effect=StopIteration) as call:
        with pytest.raises(StopIteration):
            trainer._setup()
    assert call.call_args.kwargs['init_params'] is init_params
    assert call.call_args.kwargs['load_module'] is not compile_only
    if not init_params:
        (tmp_path / resume).rmdir()
        trainer.checkpointer = Checkpointer()
        with pytest.raises(ValueError, match='not complete'):
            trainer._load_checkpoint()


@patch('torch.cuda.is_available', lambda: False)
@replace_all_device_with('cpu', force=True)
def test_adapter_restores_buffers_and_rejects_pretraining(tmp_path):
    args = SimpleNamespace(
        model_type=ResumeNet, compute_config=ComputeConfig(1, 1, trace_strategy='cpu'),
        create_model=ResumeNet, tracing_from_weights=None, model=SimpleNamespace(args={}),
        precision=dict(param='none', buffer='none', input='none', grad='none'),
        gen_savedir=tmp_path, gen_reuse='match', gen_max_workers=1, instance_name='trim_adapter',
        pas_policy='dp', broadcast_strategy='none', compile_mode=False,
        micro_batch_size=1, global_batch_size=1, update_freq=1,
    )
    adapter = ModuleParallelizeConfigAdapter(args)
    x = torch.tensor([3., 2.])
    adapter.parallelize(x, load_module=False)
    folder = next(tmp_path.rglob(ParallelModule.COMPUTE_CONFIG_FILE)).parent
    (folder / FxModuleParser.ATTR_CONTENT_FILE_0).unlink()
    with mock_cube_env(0, 1), mock_dist(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        args.tracing_from_weights = 'pretrain.ckpt'
        with raises_with_cause(RuntimeError, match='existing files do not match'):
            adapter.parallelize(x)
        args.tracing_from_weights = None
        model = adapter.parallelize(x, init_params=False, build_buckets=False)
        model.load_merged_state_dict({'weight': torch.tensor([10., 11.]), 'bias': torch.tensor([7., 8.])})
        torch.testing.assert_close(model(x), torch.tensor([43., 37.]))
        torch.save({}, folder / FxModuleParser.NON_PERSISTENT_BUFFER_FILE)
        with pytest.raises(RuntimeError, match='non-persistent buffer'):
            adapter.parallelize(x, init_params=False, build_buckets=False)
