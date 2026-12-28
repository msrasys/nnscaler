# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pickle
import shutil

import pytest
import torch

from nnscaler.parallel import (
    ComputeConfig, ReuseType, _broadcast_gen_files, _load_parallel_module_class,
    _prepare_and_check_reusable, _prepare_namespace,
)
from nnscaler.runtime.module import ParallelModule, _load_compact_attr_maps
from tests.parallel_module.test_override import MyModule, _to_cube_model
from tests.utils import replace_all_device_with


def compact(maps, indices):
    return {'version': 1, 'unique_payloads': [pickle.dumps(m) for m in maps], 'rank_to_variant': indices}


def param(start=0):
    return dict(tid=17, orig_name='linear.weight', dtype=torch.bfloat16, is_param=True,
                val_chunks=1, shape=(8,), sub_shape=(4,), slicers=(slice(start, start + 4),))


def test_replica_local_names_and_inactive_ranks(tmp_path):
    path = tmp_path / ParallelModule.ATTR_META_COMPACT_FILE
    data = compact([{'w_1': param()}, {}, {'w_2': param()}], [0, 1, 2, 1])
    path.write_bytes(pickle.dumps(data))
    a, b, c, d = _load_compact_attr_maps(path, 4, 2)
    assert list(a) == ['w_1'] and list(c) == ['w_2'] and a['w_1'] == c['w_2']
    assert b is d and not b


def test_scalar_attribute_metadata_is_accepted(tmp_path):
    # What code generation records for a 0-d parameter or buffer such as `num_batches_tracked`.
    scalar = dict(tid=3, orig_name='bn.num_batches_tracked', dtype=torch.int64, is_param=False,
                  val_chunks=1, shape=(), sub_shape=(1,), slicers=())
    path = tmp_path / ParallelModule.ATTR_META_COMPACT_FILE
    path.write_bytes(pickle.dumps(compact([{'count_1': scalar, 'w_1': param()}], [0, 0])))
    first, second = _load_compact_attr_maps(path, 2, 1)
    assert first is second and first['count_1'].sub_shape == (1,)


@pytest.mark.parametrize('bad, error', [
    ({'version': True}, 'version'), ({'version': 2}, 'version'),
    ({'rank_to_variant': [0]}, 'plan/runtime'), ({'world_size': 4}, 'plan/runtime'),
    ({'rank_to_variant': [0, False]}, 'index'), ({'rank_to_variant': [0, 1]}, 'index'),
    ({'rank_to_variant': [-1, 0]}, 'index'), ({'unique_payloads': [3]}, 'payloads'),
    ({'unique_payloads': [b'xxx']}, 'variant'), ({'unique_payloads': [pickle.dumps([])]}, 'variant'),
    ({'unique_payloads': [pickle.dumps({'w': dict(param(), dtype='bf16')})]}, 'invalid fields'),
    ({'unique_payloads': [pickle.dumps({'w': dict(param(), sub_shape=(8,))})]}, 'shard shape'),
    ({'unique_payloads': [pickle.dumps({'w': dict(param(), shape=(), slicers=(), sub_shape=(2,))})]}, 'shard shape'),
    (compact([{'w': param()}, {'w': param(4)}], [0, 1]), 'replicas disagree'),
])
def test_reject_invalid_compact_attr_metadata(tmp_path, bad, error):
    path = tmp_path / ParallelModule.ATTR_META_COMPACT_FILE
    path.write_bytes(pickle.dumps(compact([{'w': param()}], [0, 0]) | bad))
    with pytest.raises(ValueError, match=error):
        _load_compact_attr_maps(path, 2, 1)


@replace_all_device_with('cpu', force=True)
def test_compact_match_load_and_regenerate(tmp_path):
    cfg = ComputeConfig(1, 2)
    inst = 'compact'
    _to_cube_model(MyModule, cfg, tmp_path, ReuseType.OVERRIDE, inst, load_module=False)
    _, folder = _prepare_namespace(tmp_path, MyModule, inst)
    modern = folder / ParallelModule.ATTR_META_MERGED_FILE
    legacy = folder / ParallelModule.ATTR_META_COMPACT_FILE
    one, = pickle.loads(modern.read_bytes())
    modern.unlink()
    legacy.write_bytes(pickle.dumps(compact([one], [0, 0])))
    with pytest.raises(RuntimeError, match='do not match'):
        _prepare_and_check_reusable(tmp_path, MyModule, cfg, inst, ReuseType.MATCH)
    shutil.copyfile(folder / 'gencode0.py', folder / 'gencode1.py')
    assert _prepare_and_check_reusable(tmp_path, MyModule, cfg, inst, ReuseType.MATCH) == (folder, True)
    with pytest.raises(RuntimeError, match='do not match'):
        _prepare_and_check_reusable(tmp_path, MyModule, ComputeConfig(2, 2), inst, ReuseType.MATCH)
    cls = _load_parallel_module_class(MyModule, gen_savedir=tmp_path, instance_name=inst, rank=1)
    assert cls.get_attr_meta_map(0) == cls.get_attr_meta_map(1) and cls.get_attr_meta_map(1)
    # Use a fresh namespace so the imported module cannot be overwritten by the test.
    _, correction = _prepare_namespace(tmp_path, MyModule, 'compact_retry')
    shutil.copytree(folder, correction, dirs_exist_ok=True)
    (correction / ParallelModule.ATTR_META_COMPACT_FILE).write_bytes(pickle.dumps(compact([one], [0, 4])))
    with pytest.raises(ValueError, match='index'):
        _prepare_and_check_reusable(tmp_path, MyModule, cfg, 'compact_retry', ReuseType.MATCH)
    _to_cube_model(MyModule, cfg, tmp_path, ReuseType.MOO, 'compact_retry', load_module=False)
    assert (correction / ParallelModule.ATTR_META_MERGED_FILE).is_file()
    assert not (correction / ParallelModule.ATTR_META_COMPACT_FILE).exists()


@pytest.mark.parametrize('source_attr,old_attr', [
    (ParallelModule.ATTR_META_MERGED_FILE, ParallelModule.ATTR_META_COMPACT_FILE),
    (ParallelModule.ATTR_META_COMPACT_FILE, ParallelModule.ATTR_META_MERGED_FILE),
])
def test_code_broadcast_replaces_attr_format(tmp_path, monkeypatch, source_attr, old_attr):
    _, folder = _prepare_namespace(tmp_path, MyModule, 'attrs')
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '1')
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 2)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: None)
    monkeypatch.setattr('nnscaler.parallel.broadcast_files', lambda groups: None)
    received = []

    def capture(obj, src):
        if obj[0] is None:
            obj[0] = received[0]
        else:
            received.append(obj[0])

    monkeypatch.setattr(torch.distributed, 'broadcast_object_list', capture)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    (folder / source_attr).touch()
    (folder / 'gencode0.py').touch()
    _broadcast_gen_files(MyModule, gen_savedir=tmp_path, instance_name='attrs', broadcast_strategy='code')
    assert set(received[0]) == {source_attr, 'gencode0.py'}
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 1)
    (folder / old_attr).touch()
    _broadcast_gen_files(MyModule, gen_savedir=tmp_path, instance_name='attrs', broadcast_strategy='code')
    assert not (folder / old_attr).exists() and (folder / source_attr).exists()
