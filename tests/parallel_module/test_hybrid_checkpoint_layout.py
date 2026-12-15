# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import copy
from unittest.mock import patch

import pytest
import torch

import nnscaler
from nnscaler.flags import RuntimeFlag
from nnscaler.runtime.hybrid_optimizer import HybridOptConfig, HybridSubOptConfig
from .common import assert_equal
from ..utils import mock_reducer_env


@pytest.fixture
def make_model(tmp_path, monkeypatch):
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))

    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), patch('torch.distributed.broadcast_object_list'):
        linear = nnscaler.parallelize(
            torch.nn.Linear(2, 2, bias=False), {'input': torch.ones(1, 2)}, 'dp',
            nnscaler.ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=tmp_path,
            build_module_buckets=False,
        )

        def build(*, swap=False, reverse=False, lr=0.01):
            model = torch.nn.Module()
            for name in (('right', 'left') if reverse else ('left', 'right')):
                model.register_parameter(name, torch.nn.Parameter(torch.ones(2, 2)))
            model.block = type(linear)(build_buckets=False)
            opt = nnscaler.build_optimizer(
                model, nnscaler.HybridOptimizer,
                param_clss_fn=lambda name: (int((name == 'left') != swap), 0),
                config=HybridOptConfig(optimizers=[
                    HybridSubOptConfig(type=torch.optim.Adam, options={'lr': lr}),
                    HybridSubOptConfig(type=torch.optim.AdamW, options={'lr': lr * 2}),
                ]),
            )
            return model, opt

        yield build


def _step(model, optimizer):
    optimizer.zero_grad()
    for i, (_, p) in enumerate(sorted(model.named_parameters()), 1):
        p.grad = torch.full_like(p, float(i))
    optimizer.step()


@pytest.mark.parametrize('route', ['sharded', 'all_ranks', 'merged'])
@pytest.mark.parametrize('change', ['none', 'classification', 'param_map', 'reverse_param_map'])
def test_hybrid_shard_identity_before_load(make_model, change, route):
    source, src_opt = make_model()
    target, dst_opt = make_model(swap=change == 'classification', lr=0.05)
    _step(source, src_opt)
    # A file read owns its storage. CPU Adam may update the supplied tensors in place.
    model, opt = copy.deepcopy((source.state_dict(), src_opt.state_dict()))
    if change in ('param_map', 'reverse_param_map'):
        opt['param_groups'][0][change].clear()
    before = copy.deepcopy(target.state_dict())

    def load():
        if route == 'merged':
            merged_model, merged_opt = nnscaler.merge_state_dicts([model], [opt])
            nnscaler.load_merged_state_dict(target, merged_model, dst_opt, merged_opt, device='cpu')
        elif route == 'all_ranks':
            nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [opt], device='cpu')
        else:
            nnscaler.load_sharded_state_dict(target, model, dst_opt, opt, device='cpu')

    if change != 'none':
        with pytest.raises(ValueError, match='Hybrid.*layout'):
            load()
        assert_equal(target.state_dict(), before)
        return

    load()
    _step(source, src_opt)
    _step(target, dst_opt)
    assert_equal(source.state_dict(), target.state_dict())


def test_hybrid_reshard_remaps_local_ids_without_changing_group_options(make_model):
    source, src_opt = make_model()
    target, dst_opt = make_model(reverse=True, lr=0.05)
    _step(source, src_opt)
    model, opt = copy.deepcopy((source.state_dict(), src_opt.state_dict()))
    before = copy.deepcopy(opt)
    with patch.object(dst_opt, 'load_state_dict', wraps=dst_opt.load_state_dict) as load:
        nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [opt], device='cpu')
        local = load.call_args.args[0]
    assert local['param_groups'][0]['param_map'] != opt['param_groups'][0]['param_map']
    assert_equal(local['param_groups'], dst_opt.state_dict()['param_groups'])
    assert_equal(opt, before)
    _step(source, src_opt)
    _step(target, dst_opt)
    assert_equal(source.state_dict(), target.state_dict())


def test_load_reuses_target_group_ids_without_exporting_live_state(make_model, monkeypatch):
    model, optimizer = make_model()
    _step(model, optimizer)
    saved = copy.deepcopy(optimizer.state_dict())

    def unexpected_export():
        pytest.fail('Loading should not flatten the destination optimizer state')

    for child in optimizer.optimizers:
        monkeypatch.setattr(child, 'state_dict', unexpected_export)
    optimizer.load_state_dict(saved)
    _step(model, optimizer)
