# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch

from nnscaler.cli.trainer import Trainer, _rank_files_need_reshard


@pytest.mark.parametrize('collect_only', [False, True])
def test_trainer_rejects_different_updates_before_assembly(collect_only):
    files = [{'train_status': {'finished_train_steps': step}, 'train_args': {'model': {}}}
             for step in (12, 13)]
    with pytest.raises(ValueError, match='Inconsistent training steps'):
        Trainer._merge_checkpoint(['a', 'b'], checkpointer=Mock(load=Mock(side_effect=files)),
                                  collect_only=collect_only)


def test_direct_resume_rejects_different_updates_before_installing_weights(tmp_path, monkeypatch):
    trainer = object.__new__(Trainer)
    trainer.rank, trainer.world_size = 0, 2
    trainer.train_args = Mock()
    checkpoint = trainer.train_args.checkpoint
    checkpoint.get_resume_checkpoint.return_value = tmp_path
    checkpoint.resume_from.with_merged = False
    trainer.checkpointer = Mock()
    trainer.checkpointer.list_checkpoints.return_value = [tmp_path / f'{r}.ckpt' for r in range(2)]
    trainer.checkpointer.load_for_rank.return_value = {'model': {}, 'train_status': {'finished_train_steps': 1}}
    trainer._align_rank_file = Mock(return_value={})
    trainer.hook = Mock()

    def reduce(decision, op):
        assert op == torch.distributed.ReduceOp.MAX
        assert decision.tolist() == [0, 1, -1]
        decision[1] = 2

    monkeypatch.setattr(torch.distributed, 'get_backend', lambda: 'gloo')
    monkeypatch.setattr(torch.distributed, 'all_reduce', reduce)
    with pytest.raises(ValueError, match='Inconsistent training steps'):
        trainer._load_checkpoint()
    trainer.hook.on_load_checkpoint.assert_not_called()


@pytest.mark.parametrize('local,peer,expected', [
    ({}, [1, -1, -(2**63)], False),
    ({}, [0, 0, 0], ValueError),
    (None, [0, 12, -12], True),
    ({'finished_train_steps': 12}, [2, -1, -(2**63)], True),
    ({'finished_train_steps': 0}, [0, 0, 0], False),
    ({'finished_train_steps': 2**62}, [0, 2**62, -(2**62)], False),
    ({'finished_train_steps': 2**63 - 1}, [2, -1, -(2**63)], True),
    ({'finished_train_steps': 12}, [0, 11, -11], ValueError),
    ({'finished_train_steps': 12}, [2, 13, -13], ValueError),
    ({'finished_train_steps': 12}, [2, 12, -12], True),
    ({}, [2, -1, -(2**63)], True),
    ({'finished_train_steps': 2**63}, [0, 12, -12], ValueError),
    ({'finished_train_steps': True}, [0, 1, -1], ValueError),
    ({'finished_train_steps': None}, [1, -1, -(2**63)], ValueError),
    ('broken', [2, -1, -(2**63)], ValueError),
    ({'finished_train_steps': 8}, [0, -2, 2], ValueError),
])
def test_rank_file_decision(monkeypatch, local, peer, expected):
    def reduce(decision, op):
        assert decision.dtype == torch.int64 and op == torch.distributed.ReduceOp.MAX
        decision.copy_(torch.maximum(decision, torch.tensor(peer)))

    monkeypatch.setattr(torch.distributed, 'get_backend', lambda: 'gloo')
    monkeypatch.setattr(torch.distributed, 'all_reduce', reduce)
    state = None if local is None else {'train_status': local}
    if expected is ValueError:
        with pytest.raises(ValueError, match='(Inconsistent|Invalid) training step'):
            _rank_files_need_reshard(state, 'test')
    else:
        assert _rank_files_need_reshard(state, 'test') is expected


def _verify_migration_progress(rank, directory, world_size):
    dist = torch.distributed
    dist.init_process_group('gloo', init_method=(directory / 'gloo').as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=30))
    try:
        trainer = object.__new__(Trainer)
        trainer.rank, trainer.local_rank, trainer.world_size = rank, rank, world_size
        trainer.train_args = Mock()
        checkpoint = trainer.train_args.checkpoint
        checkpoint.get_resume_checkpoint.return_value = directory
        checkpoint.resume_from.with_merged = None
        checkpoint.resume_from.save_memory = False
        checkpoint.resume_from.slow_fs = True
        trainer.checkpointer = Mock()
        trainer.checkpointer.list_checkpoints.return_value = [directory / f'{r}.ckpt' for r in range(world_size)]
        trainer.checkpointer.load_for_rank.return_value = {
            'model': {}, 'train_status': {'finished_train_steps': 12 + rank} if rank < 2 else {},
        }
        # Rank 1 needs migration. A third rank with no step must not hide
        # the disagreement between ranks 0 and 1.
        trainer._align_rank_file = Mock(return_value=None if rank == 1 else {})
        trainer._merge_checkpoint = Mock(side_effect=AssertionError('unexpected leader merge'))
        trainer._broadcast_merged_state_dict = Mock(side_effect=AssertionError('unexpected broadcast'))
        with pytest.raises(ValueError, match='Inconsistent training steps'):
            trainer._load_checkpoint()

        # Legacy shards without progress metadata still allow reassembly.
        assert _rank_files_need_reshard({'train_status': {}}, directory, layout_changed=rank == 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='Gloo unavailable')
@pytest.mark.parametrize('world_size', [2, 3])
def test_automatic_migration_rejects_inconsistent_updates_on_all_ranks(tmp_path, world_size):
    torch.multiprocessing.spawn(_verify_migration_progress, args=(tmp_path, world_size), nprocs=world_size)


@pytest.mark.parametrize('local_matches', [True, False])
@pytest.mark.parametrize('rank,save_memory', [(0, True), (1, True), (0, False)])
def test_reshard_reuses_original_rank_file_even_when_only_peer_layout_changed(
    tmp_path, monkeypatch, rank, local_matches, save_memory,
):
    trainer = object.__new__(Trainer)
    trainer.rank, trainer.world_size = rank, 2
    trainer.train_args = Mock()
    checkpoint = trainer.train_args.checkpoint
    checkpoint.get_resume_checkpoint.return_value = tmp_path
    checkpoint.resume_from.with_merged = None
    checkpoint.resume_from.save_memory = save_memory
    trainer.checkpointer = Mock()
    paths = [tmp_path / f'{r}.ckpt' for r in range(2)]
    original = [
        {'model': {f'old_{r}': torch.tensor([r])}, 'optimizer': {'original': r},
         'rank': r, 'train_status': {'finished_train_steps': 8},
         'train_args': {'model': {}, 'checkpoint': {'save_type': 'sharded'}}, 'nnscaler': {}}
        for r in range(2)
    ]
    trainer.checkpointer.list_checkpoints.return_value = paths
    trainer.checkpointer.load_for_rank.return_value = original[rank]
    trainer.checkpointer.load.return_value = original[1 - rank]
    trainer.model, trainer.optimizer = Mock(), Mock()
    trainer._align_rank_file = Mock(return_value={'aligned': 1} if local_matches else None)

    def peer_changed(state, path, *, layout_changed):
        assert state is original[rank]
        assert layout_changed is not local_matches
        return True

    monkeypatch.setattr('nnscaler.cli.trainer._rank_files_need_reshard', peer_changed)

    class ReachedAssembly(Exception):
        pass

    def assemble(module, states, optimizer, opt_states):
        for r in range(2):
            assert list(states[r]) == [f'old_{r}']
            assert states[r][f'old_{r}'] is original[r]['model'][f'old_{r}']
            assert opt_states[r] is original[r]['optimizer']
        raise ReachedAssembly

    monkeypatch.setattr('nnscaler.cli.trainer._rank_state_dict_parts', assemble)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda: None)
    monkeypatch.setattr('nnscaler.merge_state_dicts', lambda states, opt: assemble(None, states, None, opt))
    with pytest.raises(ReachedAssembly):
        trainer._load_checkpoint()
    trainer.checkpointer.load_for_rank.assert_called_once_with(tmp_path, rank)
    trainer.checkpointer.load.assert_called_once_with(paths[1 - rank])


def test_preloaded_rank_still_validates_saved_progress(tmp_path):
    files = [tmp_path / f'{r}.ckpt' for r in range(2)]
    left, right = [{'train_status': {'finished_train_steps': i}} for i in (1, 2)]
    reader = Mock(load=Mock(return_value=right))
    with pytest.raises(ValueError, match='Inconsistent training steps'):
        Trainer._merge_checkpoint(files, checkpointer=reader, collect_only=True, preloaded={files[0]: left})
    reader.load.assert_called_once_with(files[1])


@pytest.mark.parametrize('bad_step', [None, True, -1, 2**63, 1.0])
def test_merge_rejects_malformed_progress(bad_step):
    state = {'train_status': {'finished_train_steps': bad_step}}
    with pytest.raises(ValueError, match='Invalid training step'):
        Trainer._merge_checkpoint(['a'], checkpointer=Mock(load=Mock(return_value=state)))


@pytest.mark.parametrize('ranks', [[], [1], [0, 2]])
def test_resume_rejects_empty_or_incomplete_directory(tmp_path, ranks):
    trainer = object.__new__(Trainer)
    trainer.train_args = Mock()
    trainer.train_args.checkpoint.get_resume_checkpoint.return_value = tmp_path
    trainer.checkpointer = Mock()
    trainer.checkpointer.list_checkpoints.return_value = [tmp_path / f'{r}.ckpt' for r in ranks]
    with pytest.raises(ValueError, match='not complete'):
        trainer._load_checkpoint()
    trainer.checkpointer.load_for_rank.assert_not_called()
