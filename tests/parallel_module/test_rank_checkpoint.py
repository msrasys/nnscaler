#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import copy
import weakref
from unittest.mock import patch

import pytest
import torch

from nnscaler import (
    ComputeConfig,
    build_optimizer,
    deduped_state_dict,
    load_from_rank_state_dicts,
    load_merged_state_dict,
    load_sharded_state_dict,
    merge_state_dicts,
    trimmed_broadcast_merged_state_dict,
    parallelize,
)
from nnscaler.cli.serialization import IndexCheckpointFormat
from nnscaler.flags import RuntimeFlag
from nnscaler.parallel import _merge_state_dicts
from nnscaler.runtime import checkpoint
from nnscaler.runtime.module import ParallelModule

from .common import assert_equal, init_distributed
from .test_checkpoint import End2EndMLP, pipeline_dummy_data
from ..launch_torchrun import clone_to_cpu_recursively, launch_torchrun
from ..utils import mock_reducer_env


def _snapshot(model, optimizer):
    return clone_to_cpu_recursively([model.state_dict(), optimizer.state_dict()])


class CheckpointModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(4, 4)
        self.second = torch.nn.Linear(4, 4)
        self.second.weight = self.first.weight
        self.alias = self.first  # the same submodule under a second name: state under both prefixes
        self.register_buffer('offset', torch.arange(4.))
        self.register_buffer('cache', torch.ones(4), persistent=False)

    def forward(self, x):
        return (self.second(self.first(x)) + self.offset + self.cache).sum()


def test_load_from_rank_state_dicts_cpu(tmp_path, monkeypatch):
    # build_optimizer sets these process-wide runtime flags; restore them for later tests.
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))
    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        source = parallelize(
            CheckpointModel(), {'x': torch.ones(2, 4)}, 'tp',
            ComputeConfig(1, 1, trace_strategy='cpu'),
            gen_savedir=tmp_path,
        )
        source_opt = build_optimizer(source, torch.optim.Adam, lr=0.01)
        # Adam state is absent for all but the first parameter.
        next(source.parameters()).grad = torch.ones_like(next(source.parameters()))
        source_opt.step()
        models, optimizers = [source.state_dict()], [source_opt.state_dict()]
        snapshot = copy.deepcopy([models, optimizers])
        full_model, full_opt = merge_state_dicts(models, optimizers)
        lazy_model, lazy_opt = _merge_state_dicts(models, optimizers, lazy=True)
        assert_equal((full_model, full_opt), IndexCheckpointFormat._materialize((lazy_model, lazy_opt)))
        opt_with_flag = copy.deepcopy(optimizers)
        next(iter(opt_with_flag[0]['state'].values()))['flag'] = True
        assert_equal(
            merge_state_dicts(models, opt_with_flag),
            IndexCheckpointFormat._materialize(_merge_state_dicts(models, opt_with_flag, lazy=True)),
        )
        # Replicated parameter whose first replica has empty optimizer state and second replica has populated state.
        dup_models = [copy.deepcopy(models[0]), copy.deepcopy(models[0])]
        dup_opts = [copy.deepcopy(optimizers[0]), copy.deepcopy(optimizers[0])]
        for r in (0, 1):
            dup_models[r][ParallelModule.EXTRA_STATE_KEY]['rank'] = r
            dup_models[r][ParallelModule.EXTRA_STATE_KEY]['compute_config']['plan_ngpus'] = 2
            dup_models[r][ParallelModule.EXTRA_STATE_KEY]['compute_config']['runtime_ngpus'] = 2
            dup_opts[r][ParallelModule.EXTRA_STATE_KEY]['rank'] = r
            for cfg in dup_opts[r][ParallelModule.EXTRA_STATE_KEY]['parallel_module_configs'].values():
                cfg['plan_ngpus'] = 2
                cfg['runtime_ngpus'] = 2
        dup_opts[0]['state'] = {}
        eager_dup = merge_state_dicts(dup_models, dup_opts)
        assert eager_dup[1]['state']
        assert_equal(
            eager_dup,
            IndexCheckpointFormat._materialize(_merge_state_dicts(dup_models, dup_opts, lazy=True)),
        )
        # Missing highest-rank checkpoint (only rank 0 of a 2-rank group) must be rejected,
        # even when rank 0 owns no local tensors for the ParallelModule.
        with pytest.raises(ValueError, match='Incomplete model checkpoints'):
            _merge_state_dicts([dup_models[0]], [dup_opts[0]], lazy=True)
        empty_rank0 = {ParallelModule.EXTRA_STATE_KEY: copy.deepcopy(dup_models[0][ParallelModule.EXTRA_STATE_KEY])}
        with pytest.raises(ValueError, match='Incomplete model checkpoints'):
            _merge_state_dicts([empty_rank0], None, lazy=True)
        with pytest.raises(ValueError, match='Incomplete optimizer checkpoints'):
            _merge_state_dicts(models, [dup_opts[0]], lazy=True)
        target = type(source)()
        target_opt = build_optimizer(target, torch.optim.Adam, lr=0.03)
        load_merged_state_dict(target, full_model, target_opt, full_opt, device='cpu')
        expected = _snapshot(target, target_opt)
        for param in target.parameters():
            param.data.zero_()
        target_opt.state.clear()

        refs = []
        gather_region = checkpoint._gather_region

        def gather_one(region, shards, flat=None):
            out = gather_region(region, shards, flat)
            assert list(out.shape) == ([s.stop - s.start for s in region] if flat is None else [flat[1] - flat[0]])
            refs.append(weakref.ref(out))
            return out

        with patch.object(checkpoint, '_gather_region', side_effect=gather_one):
            load_from_rank_state_dicts(target, models, target_opt, optimizers, device='cpu')
        # Regions are the target-local shards; nothing keeps them alive after loading.
        assert refs and all(ref() is None for ref in refs)
        assert_equal(expected, _snapshot(target, target_opt))
        assert_equal(snapshot, [models, optimizers])

        plain = CheckpointModel()
        load_from_rank_state_dicts(plain, models, device='cpu')
        assert_equal(full_model, plain.state_dict())
        missing = copy.deepcopy(models)
        missing[0].pop(next(iter(source.named_parameters()))[0])
        with pytest.raises(RuntimeError, match='Missing key'):
            load_from_rank_state_dicts(target, missing, device='cpu')
        with pytest.raises(ValueError, match='Duplicate rank'):
            load_from_rank_state_dicts(target, models * 2, device='cpu')
        # a plain module whose tensor is smaller than the checkpoint's must not load a sub-region
        smaller = CheckpointModel()
        smaller.offset = torch.zeros(2)
        with pytest.raises(RuntimeError, match='size mismatch'):
            load_from_rank_state_dicts(smaller, models, device='cpu')
        empty_optimizers = copy.deepcopy(optimizers)
        empty_optimizers[0]['state'].clear()
        load_from_rank_state_dicts(target, models, target_opt, empty_optimizers, device='cpu')
        assert not target_opt.state


def test_non_parallel_optimizer_order_in_rank_checkpoints(tmp_path, monkeypatch):
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))

    def wrapper(child, names):
        model = torch.nn.Module()
        for name in names:
            model.register_parameter(name, torch.nn.Parameter(torch.ones(2)))
        model.register_buffer('offset', torch.zeros(2))
        model.child = child
        return model

    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), \
            patch('torch.distributed.broadcast_object_list'):
        child = parallelize(CheckpointModel(), {'x': torch.ones(2, 4)}, 'tp',
                            ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=tmp_path)
        source = wrapper(child, ['left', 'right'])
        source_opt = build_optimizer(source, torch.optim.Adam, lr=0.01)
        source.left.grad = torch.ones_like(source.left)
        source.right.grad = -torch.ones_like(source.right)
        source_opt.step()
        model_state, opt_state = source.state_dict(), source_opt.state_dict()

        target = wrapper(type(child)(), ['right', 'left'])
        target_opt = build_optimizer(target, torch.optim.Adam, lr=0.02)
        duplicate = dict(opt_state, **{checkpoint._OPTIMIZER_NON_PARALLEL_NAMES_KEY: ['left', 'left']})
        with pytest.raises(ValueError, match='Duplicate non-parallel optimizer parameter names'):
            load_from_rank_state_dicts(target, [model_state], target_opt, [duplicate], device='cpu')
        with pytest.raises(ValueError, match='non-parallel parameter order changed'):
            target_opt.load_state_dict(opt_state)
        with pytest.raises(ValueError, match='non-parallel parameter order changed'):
            checkpoint.align_state_dict_names(target, model_state, target_opt, opt_state)

        # The all-rank loader has source names, so it can safely attach the
        # two different Adam slots even if the model dictionary is reordered.
        shuffled = dict(reversed(model_state.items()))
        load_from_rank_state_dicts(target, [shuffled], target_opt, [opt_state], device='cpu')
        assert_equal(source_opt.state[source.left], target_opt.state[target.left])
        assert_equal(source_opt.state[source.right], target_opt.state[target.right])
        assert not torch.equal(target_opt.state[target.left]['exp_avg'], target_opt.state[target.right]['exp_avg'])

        # An old checkpoint has no names. Unchanged registration must still
        # resume for both the direct PyTorch and the all-rank path.
        old = opt_state.copy()
        del old[checkpoint._OPTIMIZER_NON_PARALLEL_NAMES_KEY]
        with pytest.raises(ValueError, match='legacy non-parallel optimizer parameters'):
            checkpoint.align_state_dict_names(target, model_state, target_opt, old)
        load_from_rank_state_dicts(target, [model_state], target_opt, [old], device='cpu')
        assert_equal(source_opt.state[source.left], target_opt.state[target.left])
        assert_equal(source_opt.state[source.right], target_opt.state[target.right])
        target = wrapper(type(child)(), ['left', 'right'])
        target_opt = build_optimizer(target, torch.optim.Adam, lr=0.02)
        target_opt.load_state_dict(old)
        assert_equal(source_opt.state[source.right], target_opt.state[target.right])
        target_opt.state.clear()
        load_from_rank_state_dicts(target, [model_state], target_opt, [old], device='cpu')
        assert_equal(source_opt.state[source.left], target_opt.state[target.left])
        assert_equal(source_opt.state[source.right], target_opt.state[target.right])

        # Trimmed merged files also pass through the checked sharded loader.
        full_model, full_opt = merge_state_dicts([model_state], [old])
        def gather_one(value, dest, **kwargs):
            dest[0] = value

        target_opt.state.clear()
        with patch('torch.distributed.gather_object', side_effect=gather_one):
            local_model, local_opt = trimmed_broadcast_merged_state_dict(
                target, full_model, target_opt, full_opt, device='cpu')
        load_sharded_state_dict(target, local_model, target_opt, local_opt, device='cpu')
        assert_equal(source_opt.state[source.left], target_opt.state[target.left])
        assert_equal(source_opt.state[source.right], target_opt.state[target.right])


@pytest.mark.parametrize('broadcast', [False, True])
def test_merged_adamw_follows_names_across_registration_order(tmp_path, monkeypatch, broadcast):
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))

    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), patch('torch.distributed.broadcast_object_list'):
        block = parallelize(
            torch.nn.Linear(2, 2, bias=False), {'input': torch.ones(1, 2)}, 'dp',
            ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=tmp_path,
        )

        def build(order):
            model = torch.nn.Module()
            for name in order:
                layer = type(block)() if name == 'block' else torch.nn.Linear(2, 2, bias=False)
                model.add_module(name, layer)
            return model, build_optimizer(model, torch.optim.AdamW, lr=0.01)

        def step(model, opt, first):
            opt.zero_grad()
            for name, param in model.named_parameters():
                if first and name == 'unused.weight':
                    continue
                grad = {'left.weight': 1., 'right.weight': 4.}.get(name, 2.) if first else 3.
                param.grad = torch.full_like(param, grad)
            opt.step()

        def snapshot(model, opt):
            return {name: (param, opt.state.get(param)) for name, param in model.named_parameters()}

        source, src_opt = build(['left', 'right', 'block', 'unused'])
        step(source, src_opt, True)
        weights, state = merge_state_dicts([source.state_dict()], [src_opt.state_dict()])
        # The two moments differ even though all four parameters have the same shape.
        # Include an unused slot and move it across the parallel layer as well.
        target, dst_opt = build(['right', 'unused', 'block', 'left'])
        state = copy.deepcopy(state)
        if broadcast:
            def gather_one(value, dest, **kwargs):
                dest[0] = value

            with patch('torch.distributed.gather_object', side_effect=gather_one):
                local_model, local_opt = trimmed_broadcast_merged_state_dict(
                    target, weights, dst_opt, state, device='cpu')
            load_sharded_state_dict(target, local_model, dst_opt, local_opt, device='cpu')
        else:
            broken = dict(state, **{checkpoint._OPTIMIZER_NON_PARALLEL_NAMES_KEY: ['left.weight'] * 3})
            with pytest.raises(ValueError, match='non-parallel optimizer parameters'):
                load_merged_state_dict(target, weights, dst_opt, broken, device='cpu')
            load_merged_state_dict(target, weights, dst_opt, state, device='cpu')

        assert_equal(snapshot(source, src_opt), snapshot(target, dst_opt))
        step(source, src_opt, False)
        step(target, dst_opt, False)
        assert_equal(snapshot(source, src_opt), snapshot(target, dst_opt))


# The general path copies the short runs of these small tensors by positions by default;
# a minimum run of 1 copies them as slices, and a block of 1 splits the positions into many batches.
@pytest.mark.parametrize('min_slice_run, block_numel', [
    (checkpoint._MIN_SLICE_RUN, checkpoint._GATHER_BLOCK_NUMEL), (1, checkpoint._GATHER_BLOCK_NUMEL), (checkpoint._MIN_SLICE_RUN, 1),
])
def test_gather_region(monkeypatch, min_slice_run, block_numel):
    monkeypatch.setattr(checkpoint, '_MIN_SLICE_RUN', min_slice_run)
    monkeypatch.setattr(checkpoint, '_GATHER_BLOCK_NUMEL', block_numel)
    full = torch.arange(6 * 8, dtype=torch.float32).view(6, 8)
    box = (slice(0, 6), slice(0, 8))
    # Column shards (box shaped), row shards flattened in ZeRO-3 style, and a scalar.
    column_shards = [checkpoint._Shard((slice(0, 6), slice(c, c + 4)), None, full[:, c:c + 4].clone()) for c in (0, 4)]
    flat_shards = [checkpoint._Shard(box, (lo, hi), full.reshape(-1)[lo:hi].clone()) for lo, hi in ((0, 20), (20, 40), (40, 48))]
    for shards in (column_shards, flat_shards):
        for target in ((slice(1, 5), slice(2, 7)), (slice(0, 3), slice(0, 8)), (slice(3, 6), slice(5, 8))):
            assert_equal(checkpoint._gather_region(target, shards), full[target])
    scalar = torch.tensor(3.0)
    assert_equal(checkpoint._gather_region((), [checkpoint._Shard((), None, scalar)]), scalar)
    assert_equal(checkpoint._gather_region((), [checkpoint._Shard((), (0, 1), scalar.reshape(1))]), scalar)
    # Flattened target ranges (ZeRO-3 chunks of a box) from box shards and from flat shards,
    # with row-aligned boxes (contiguous runs) and column-split boxes (scattered positions).
    row_shards = [checkpoint._Shard((slice(r, r + 3), slice(0, 8)), None, full[r:r + 3].clone()) for r in (0, 3)]
    for shards in (column_shards, flat_shards, row_shards):
        for target in (box, (slice(1, 5), slice(0, 8)), (slice(2, 6), slice(3, 8))):
            region = full[target].reshape(-1)
            for lo, hi in ((0, region.numel()), (5, 17), (region.numel() - 4, region.numel())):
                assert_equal(checkpoint._gather_region(target, shards, (lo, hi)), region[lo:hi])
    # Overlapping shards are allowed; a gap is not, even if the element count matches.
    overlapping = [checkpoint._Shard(box, None, full.clone())] + column_shards
    assert_equal(checkpoint._gather_region(box, overlapping), full)
    with pytest.raises(ValueError, match='Incomplete checkpoint shards'):
        checkpoint._gather_region(box, [column_shards[0], column_shards[0]])


class MixedCheckpointModel(torch.nn.Module):
    def __init__(self, config, savedir, instance_name):
        super().__init__()
        self.pre = torch.nn.Linear(4, 4)
        self.block = parallelize(
            torch.nn.Linear(4, 4), {'input': torch.randn(2, 4, device='cuda')},
            'tp', config, gen_savedir=savedir, instance_name=instance_name,
        )
        self.post = torch.nn.Linear(4, 1)

    def forward(self, x):
        return self.post(self.block(self.pre(x))).sum()


def _load_rank_checkpoint_worker(tmp_path, source_zero, target_zero, mixed):
    init_distributed()
    source_config = ComputeConfig(2, 4, use_zero=source_zero, use_end2end=not mixed)
    if mixed:
        source = MixedCheckpointModel(source_config, tmp_path, 'source').cuda()
        source_samples = torch.randn(2, 4, device='cuda')
    else:
        source = parallelize(
            End2EndMLP(), {'data': pipeline_dummy_data()}, 'tp', source_config,
            gen_savedir=tmp_path, instance_name='source',
        ).cuda()
        source_samples = [pipeline_dummy_data(), pipeline_dummy_data()]
    source_opt = build_optimizer(source, torch.optim.Adam, compute_config=source_config, lr=0.01)
    if mixed:
        source(source_samples).backward()
    else:
        source.train_step(source_samples)
    source_opt.step()
    source_model_state, source_optimizer_state = deduped_state_dict(source, source_opt)
    checkpoints = [None] * 4
    torch.distributed.all_gather_object(
        checkpoints,
        clone_to_cpu_recursively({'model': source_model_state, 'optimizer': source_optimizer_state}),
    )
    models = [state['model'] for state in reversed(checkpoints)]
    optimizers = [state['optimizer'] for state in reversed(checkpoints)]
    snapshot = copy.deepcopy([models, optimizers])
    full_model, full_opt = merge_state_dicts(models, optimizers)
    lazy_model, lazy_opt = _merge_state_dicts(models, optimizers, lazy=True)
    assert_equal((full_model, full_opt), IndexCheckpointFormat._materialize((lazy_model, lazy_opt)))

    target_config = ComputeConfig(
        1 if mixed else 4, 4, use_zero=target_zero, use_end2end=not mixed,
        pas_config={} if mixed else {
            'pipeline_nmicros': 2, 'pipeline_nstages': 2, 'pipeline_scheduler': '1f1b',
        },
    )
    if mixed:
        target = MixedCheckpointModel(target_config, tmp_path, 'target').cuda()
        samples = torch.randn(2, 4, device='cuda')
    else:
        target = parallelize(
            End2EndMLP(), {'data': pipeline_dummy_data()}, 'hybrid', target_config,
            gen_savedir=tmp_path, instance_name='target',
        ).cuda()
        samples = [pipeline_dummy_data(), pipeline_dummy_data()]
    target_opt = build_optimizer(target, torch.optim.Adam, compute_config=target_config, lr=0.03)
    # The reference loader may share CPU step storage with the merged checkpoint.
    load_merged_state_dict(target, full_model, target_opt, copy.deepcopy(full_opt))
    expected = _snapshot(target, target_opt)

    def step():
        target_opt.zero_grad()
        if mixed:
            target(samples).backward()
        else:
            target.train_step(samples)
        target_opt.step()

    step()
    expected_next = _snapshot(target, target_opt)
    target_opt.zero_grad()
    for param in target.parameters():
        param.data.zero_()
    target_opt.state.clear()
    load_from_rank_state_dicts(target, models, target_opt, optimizers)
    assert_equal(expected, _snapshot(target, target_opt))
    assert_equal(snapshot, [models, optimizers])
    step()
    assert_equal(expected_next, _snapshot(target, target_opt))
    assert_equal(snapshot, [models, optimizers])
    if source_zero == 0 and not mixed:
        incomplete = copy.deepcopy(optimizers)
        for state in incomplete:
            if state[ParallelModule.EXTRA_STATE_KEY]['rank'] == 1:
                state['state'].clear()
        with pytest.raises(ValueError, match='Incomplete checkpoint shards'):
            load_from_rank_state_dicts(target, models, target_opt, incomplete)
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='lack of gpu devices')
# Cover ZeRO 0/1/3 on both sides and both directions of ZeRO on non-parallel parameters.
@pytest.mark.parametrize('source_zero,target_zero,mixed', [
    (0, 1, False), (3, 0, False),
    (0, 3, True), (1, 0, True),
])
def test_load_from_rank_state_dicts(tmp_path, source_zero, target_zero, mixed):
    launch_torchrun(4, _load_rank_checkpoint_worker, tmp_path, source_zero, target_zero, mixed)


def test_direct_optimizer_load_checks_offsets_even_with_unchanged_names(tmp_path, monkeypatch):
    for flag in ('skip_reducer', 'skip_zero_grad'):
        monkeypatch.setattr(RuntimeFlag, flag, getattr(RuntimeFlag, flag))

    with mock_reducer_env(0, 1), patch('torch.distributed.barrier'), patch('torch.distributed.broadcast_object_list'):
        block = parallelize(
            torch.nn.Linear(2, 2, bias=False), {'input': torch.ones(1, 2)}, 'dp',
            ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=tmp_path,
        )

        def build(order):
            model = torch.nn.Module()
            for name in order:
                layer = type(block)() if name == 'block' else torch.nn.Linear(2, 2, bias=False)
                model.add_module(name, layer)
            return model, build_optimizer(model, torch.optim.AdamW, lr=0.01)

        source, src_opt = build(['left', 'block', 'right'])
        for i, p in enumerate(source.parameters(), 1):
            p.grad = torch.full_like(p, float(i))
        src_opt.step()
        target, dst_opt = build(['block', 'left', 'right'])
        assert src_opt._non_parallel_param_names == dst_opt._non_parallel_param_names
        saved = src_opt.state_dict()
        with pytest.raises(ValueError, match='parallel_module_locs'):
            dst_opt.load_state_dict(saved)
        assert not dst_opt.state
        load_from_rank_state_dicts(target, [source.state_dict()], dst_opt, [saved], device='cpu')
        assert_equal(src_opt.state[source.left.weight], dst_opt.state[target.left.weight])
        assert_equal(src_opt.state[source.right.weight], dst_opt.state[target.right.weight])
