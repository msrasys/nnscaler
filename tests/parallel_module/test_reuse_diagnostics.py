# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import importlib
from dataclasses import asdict, replace

import pytest
import torch

from nnscaler.graph.parser import FxModuleParser
from nnscaler.parallel import ComputeConfig, ReuseType, _prepare_and_check_reusable
from nnscaler.runtime.module import ParallelModule

parallel = importlib.import_module('nnscaler.parallel')


class Model(torch.nn.Module):
    pass


def package(tmp_path, config, legacy=False):
    folder, _ = _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)
    names = [
        *(parallel._GENCODE_FILE_TEMPLATE.format(rank) for rank in range(config.runtime_ngpus)),
        FxModuleParser.ATTR_CONTENT_FILE_0,
        FxModuleParser.ATTR_CONTENT_INDEX_FILE,
        FxModuleParser.ATTR_MAP_FILE,
        parallel._GRAPH_DUMP_FILE,
        parallel._FORWARD_ARGS_DUMP_FILE,
        ParallelModule.ORIGIN_MODULE_METADATA_FILE,
        FxModuleParser.NON_PERSISTENT_BUFFER_FILE,
    ]
    names += ([ParallelModule.ATTR_META_FILE_TEMPLATE.format(rank)
               for rank in range(config.runtime_ngpus)] if legacy else [ParallelModule.ATTR_META_FILE])
    for name in names:
        (folder / name).touch()
    ComputeConfig.safe_dump_to_file(config, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    return folder


def test_match_reuses_pickled_config_from_before_module_streams(tmp_path, monkeypatch):
    config = ComputeConfig(1, 1)
    folder = package(tmp_path, config, legacy=True)
    legacy = replace(config)
    for field in ('module_streams', 'multi_stream_ops'):
        object.__delattr__(legacy, field)
    torch.save(legacy, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    monkeypatch.setenv('NNSCALER_MODULE_STREAMS', '[{"module": "other"}]')
    _, reusable = _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)
    assert reusable


def test_retired_stream_package_follows_match_and_regenerate_policies(tmp_path, caplog):
    config = ComputeConfig(1, 1)
    folder = package(tmp_path, config)
    retired = dict(asdict(config), module_streams=[dict(module='shared', stream='expert',
                   launch_after='dispatch', overlap_backward=True, _codegen_version=41)])
    torch.save(retired, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    source = folder / parallel._GENCODE_FILE_TEMPLATE.format(0)
    with pytest.raises(RuntimeError, match='regenerate the canonical package'):
        _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)
    assert source.exists() and "stream='default'" in caplog.text
    _, reusable = _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MOO)
    assert not reusable and not source.exists()


@pytest.mark.parametrize('limit', [0, 1])
def test_reuse_of_packages_with_retired_backward_limit(tmp_path, limit):
    config = ComputeConfig(1, 1)
    folder = package(tmp_path, config)
    config_file = folder / ParallelModule.COMPUTE_CONFIG_FILE
    torch.save(dict(asdict(config), max_pending_backward_tasks=limit), config_file)
    if limit:
        with pytest.raises(ValueError, match='Regenerate the package'):
            ComputeConfig.safe_load_from_file(config_file, return_none_on_error=False)
        with pytest.raises(RuntimeError, match='regenerate the canonical package'):
            _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)
        assert (folder / 'gencode0.py').exists()
        assert _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MOO) == (folder, False)
        assert not (folder / 'gencode0.py').exists()
    else:
        assert _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH) == (folder, True)


@pytest.mark.parametrize('legacy', [False, True])
def test_reuse_reports_staged_file_mismatch(tmp_path, legacy):
    config = ComputeConfig(1, 2)
    folder = package(tmp_path, config, legacy)
    assert _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)[1]
    # An interrupted copy or a copy over an older package can leave both kinds.
    (folder / 'old_metadata.pkl').touch()
    (folder / 'gencode1.py').unlink()
    with pytest.raises(RuntimeError) as error:
        _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)
    message = str(error.value)
    assert 'ComputeConfig match: True.' in message
    assert 'Missing files: gencode1.py.' in message
    assert 'Unexpected files: old_metadata.pkl.' in message
    assert (folder / 'old_metadata.pkl').exists()


def test_reuse_reports_nested_config_difference_without_values(tmp_path):
    config = ComputeConfig(1, 1, user_config={'model_args': {'api_key': 'private-value'}})
    package(tmp_path, config)
    current = replace(config, user_config={'model_args': {'api_key': 'another-value'}})
    with pytest.raises(RuntimeError) as error:
        _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)
    message = str(error.value)
    assert 'ComputeConfig match: False.' in message
    assert 'Differing config fields: user_config.model_args.api_key.' in message
    assert 'private-value' not in message and 'another-value' not in message
    assert 'Missing files:' not in message and 'Unexpected files:' not in message


def test_reuse_reports_unreadable_config(tmp_path):
    config = ComputeConfig(1, 1)
    folder = package(tmp_path, config)
    (folder / ParallelModule.COMPUTE_CONFIG_FILE).unlink()
    with pytest.raises(RuntimeError, match='Saved compute_config.pt is missing or could not be loaded'):
        _prepare_and_check_reusable(tmp_path, Model, config, 'test', ReuseType.MATCH)


def vl_config(path, **model_overrides):
    return ComputeConfig(1, 2, user_config={
        '__from_trainer_args': {
            'model_args': {
                'model_args': {
                    'vision_encoder_path': path,
                    'vision_freeze': True,
                    'vision_patch_size': 14,
                    'd_model': 3072,
                    **model_overrides,
                },
            },
        },
    })


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('reuse', [ReuseType.MATCH, ReuseType.MOO])
def test_reuse_accepts_relocated_vision_checkpoint(tmp_path, legacy, reuse):
    saved = vl_config('/data/.cache/vision-checkpoints/Kimi-K3-ViT-init-3072')
    current = vl_config('/tmp/job-123/vision-checkpoints/Kimi-K3-ViT-init-3072')
    folder = package(tmp_path, saved, legacy)
    before_files = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    before_saved, before_current = asdict(saved), asdict(current)

    # The legacy package still records the original location; no migration is needed.
    assert _prepare_and_check_reusable(tmp_path, Model, current, 'test', reuse) == (folder, True)
    assert ComputeConfig.safe_equals(saved, current)
    assert ComputeConfig.safe_equals(current, saved)
    assert saved.graph_config == current.graph_config
    assert asdict(saved) == before_saved
    assert asdict(current) == before_current
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before_files


@pytest.mark.parametrize('field,value', [
    ('d_model', 4096),
    ('vision_freeze', False),
    ('vision_patch_size', 16),
])
def test_relocated_vision_checkpoint_still_checks_model_config(tmp_path, field, value):
    saved = vl_config('/old/vision')
    current = vl_config('/new/vision', **{field: value})
    package(tmp_path, saved)

    assert not ComputeConfig.safe_equals(saved, current)
    assert saved.graph_config != current.graph_config
    with pytest.raises(RuntimeError) as error:
        _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)
    assert f'user_config.__from_trainer_args.model_args.model_args.{field}' in str(error.value)
    assert 'vision_encoder_path' not in str(error.value)


def test_relocated_vision_checkpoint_still_checks_topology_and_files(tmp_path):
    saved = vl_config('/old/vision')
    current = vl_config('/new/vision')
    folder = package(tmp_path, saved)
    with pytest.raises(RuntimeError, match='Differing config fields: plan_ngpus'):
        _prepare_and_check_reusable(
            tmp_path, Model, replace(current, plan_ngpus=2), 'test', ReuseType.MATCH)

    (folder / 'gencode1.py').unlink()
    with pytest.raises(RuntimeError, match='Missing files: gencode1.py'):
        _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)


@pytest.mark.parametrize('nested', [False, True])
def test_reuse_does_not_ignore_vision_path_in_arbitrary_user_config(nested):
    saved = {'vision_encoder_path': '/old/vision'}
    current = {'vision_encoder_path': '/new/vision'}
    if nested:
        saved, current = {'model_args': saved}, {'model_args': current}
    saved = ComputeConfig(1, 1, user_config=saved)
    current = ComputeConfig(1, 1, user_config=current)
    assert not ComputeConfig.safe_equals(saved, current)
    assert saved.graph_config != current.graph_config


def test_graph_reuse_preserves_trace_for_relocated_vision_checkpoint(tmp_path):
    saved = vl_config('/old/vision')
    current = vl_config('/new/vision')
    folder = package(tmp_path, saved)
    graph_file = folder / parallel._GRAPH_DUMP_FILE
    graph_file.write_bytes(b'saved trace')

    assert _prepare_and_check_reusable(
        tmp_path, Model, current, 'test', ReuseType.GRAPH) == (folder, False)
    assert graph_file.read_bytes() == b'saved trace'
    assert not (folder / 'gencode0.py').exists()


def test_saved_tail_manifest_detects_added_extension_and_changed_abi(monkeypatch, tmp_path):
    from nnscaler.runtime import checkpoint_tail
    from nnscaler.runtime.stream_manifest import BackendRequirements, verify_backend_file

    key = ('backend.producer', 'backend.consumer')
    manifest = BackendRequirements({}, {})
    assert manifest.checkpoint_tail(key) is None
    path = tmp_path / 'gencode0.py'
    path.write_text(manifest.header() + '\n')
    verify_backend_file(path)
    monkeypatch.setitem(checkpoint_tail._tails, key, (0, lambda *args: False, 2))
    with pytest.raises(ValueError, match='checkpoint tail'):
        verify_backend_file(path)
    manifest = BackendRequirements({}, checkpoint_tail.registered_checkpoint_tails())
    assert manifest.checkpoint_tail(key) == 0
    path.write_text(manifest.header() + '\n')
    verify_backend_file(path)
    monkeypatch.setitem(checkpoint_tail._tails, key, (0, lambda *args: False, 3))
    with pytest.raises(ValueError, match='checkpoint tail'):
        verify_backend_file(path)


@pytest.mark.parametrize('offload', [False, True])
def test_match_legacy_packages_without_offload_schedule_version(tmp_path, offload):
    current = ComputeConfig(1, 1, cpu_offload={} if offload else None)
    folder = package(tmp_path, current)
    old = asdict(current)
    if offload:
        del old['cpu_offload']['_schedule_version']
    else:
        del old['cpu_offload']
    torch.save(old, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    if offload:
        with pytest.raises(RuntimeError, match='cpu_offload._schedule_version'):
            _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)
        _, reused = _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MOO)
        assert not reused and (folder / parallel._GRAPH_DUMP_FILE).exists()
    else:
        assert _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)[1]


def test_recompile_package_with_retired_cpu_offload_options(tmp_path):
    current = ComputeConfig(1, 1, cpu_offload={})
    folder = package(tmp_path, current)
    old = asdict(current)
    old['cpu_offload'].update(_schedule_version=3, d2h_launch_phase='forward')
    torch.save(old, folder / ParallelModule.COMPUTE_CONFIG_FILE)
    with pytest.raises(RuntimeError, match='regenerate the canonical package'):
        _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MATCH)
    _, reused = _prepare_and_check_reusable(tmp_path, Model, current, 'test', ReuseType.MOO)
    assert not reused and not (folder / parallel._GRAPH_DUMP_FILE).exists()
