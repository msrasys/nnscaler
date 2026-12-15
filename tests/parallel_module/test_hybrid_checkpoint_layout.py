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
                param_clss_fn=lambda name: (int(name == ('right' if swap else 'left')), 0),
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


@pytest.mark.parametrize('swap', [False, True])
def test_legacy_hybrid_reshard_checks_ordinary_parameter_routes(make_model, swap):
    from nnscaler.runtime.checkpoint import _OPTIMIZER_NON_PARALLEL_NAMES_KEY

    source, src_opt = make_model()
    target, dst_opt = make_model(swap=swap)
    _step(source, src_opt)
    model, opt = copy.deepcopy((source.state_dict(), src_opt.state_dict()))
    assert opt.pop(_OPTIMIZER_NON_PARALLEL_NAMES_KEY) == ['left', 'right']
    # The parallel layer keeps its owner. Only the two ordinary parameters
    # can reveal a change in the optimizer classification.
    assert src_opt._param_routes['block.weight'] == dst_opt._param_routes['block.weight']
    if swap:
        before = copy.deepcopy((target.state_dict(), dst_opt.state_dict()))
        with pytest.raises(ValueError, match='Hybrid.*layout'):
            nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [opt], device='cpu')
        assert_equal(before, (target.state_dict(), dst_opt.state_dict()))
    else:
        nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [opt], device='cpu')
        _step(source, src_opt)
        _step(target, dst_opt)
        assert_equal(source.state_dict(), target.state_dict())


def test_legacy_hybrid_rejects_ambiguous_non_parallel_keys(make_model):
    from nnscaler.runtime.checkpoint import _OPTIMIZER_NON_PARALLEL_NAMES_KEY

    source, src_opt = make_model()
    source.register_buffer('offset', torch.zeros(2, 2))
    target, dst_opt = make_model()
    target.register_buffer('offset', torch.zeros(2, 2))
    _step(source, src_opt)
    model, opt = source.state_dict(), src_opt.state_dict()
    del opt[_OPTIMIZER_NON_PARALLEL_NAMES_KEY]
    with pytest.raises(ValueError, match='legacy Hybrid optimizer layout'):
        nnscaler.merge_state_dicts([model], [opt])
    with pytest.raises(ValueError, match='legacy Hybrid optimizer layout'):
        nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [opt], device='cpu')


@pytest.mark.parametrize('frozen', ['weight', 'bias'])
def test_hybrid_frozen_parallel_parameter_owns_no_optimizer_slot(tmp_path, monkeypatch, frozen):
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))

    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), patch('torch.distributed.broadcast_object_list'):
        template = nnscaler.parallelize(
            torch.nn.Linear(2, 2), {'input': torch.ones(1, 2)}, 'dp',
            nnscaler.ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=tmp_path,
            build_module_buckets=False, instance_name=f'frozen_{frozen}',
        )

        def build():
            model = type(template)(build_buckets=False)
            for name, p in model.named_parameters():
                p.requires_grad_(model.fullmap[name].orig_name != frozen)
            opt = nnscaler.build_optimizer(
                model, nnscaler.HybridOptimizer, param_clss_fn=lambda name: (int(name == 'bias'), 0),
                config=HybridOptConfig(optimizers=[
                    HybridSubOptConfig(type=torch.optim.Adam, options={'lr': 0.01}),
                    HybridSubOptConfig(type=torch.optim.AdamW, options={'lr': 0.02}),
                ]),
            )
            return model, opt

        source, src_opt = build()
        _step(source, src_opt)
        model, opt = copy.deepcopy((source.state_dict(), src_opt.state_dict()))
        merged_model, merged_opt = nnscaler.merge_state_dicts([model], [opt])
        assert len(merged_opt['state']) == 1
        _step(source, src_opt)
        for route in ('merged', 'rank', 'broadcast'):
            target, dst_opt = build()
            if route == 'rank':
                nnscaler.load_from_rank_state_dicts(target, [model], dst_opt, [copy.deepcopy(opt)], device='cpu')
            elif route == 'merged':
                nnscaler.load_merged_state_dict(target, merged_model, dst_opt, copy.deepcopy(merged_opt), device='cpu')
            else:
                def gather_one(value, dest, **kwargs):
                    dest[0] = value

                with patch('torch.distributed.gather_object', side_effect=gather_one):
                    weights, state = nnscaler.trimmed_broadcast_merged_state_dict(
                        target, merged_model, dst_opt, copy.deepcopy(merged_opt), device='cpu')
                nnscaler.load_sharded_state_dict(target, weights, dst_opt, state, device='cpu')
            _step(target, dst_opt)
            assert_equal(source.state_dict(), target.state_dict())
            assert_equal(src_opt.state_dict(), dst_opt.state_dict())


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
