# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nnscaler.parallel import _broadcast_opt_state
from nnscaler.runtime.checkpoint_broadcast import (
    DEFAULT_CHUNK_BYTES, _copy_flat_slice, broadcast_checkpoint_tensors,
)
from tests.utils import mock_cube_env


@pytest.mark.parametrize('capacity', [1, 7, 17, 127])
def test_copy_flat_slice(capacity):
    x = torch.arange(5 * 7 * 11).reshape(5, 7, 11)
    for source in [x, x.transpose(0, 2), x[:, ::2, ::3], x[:1].expand(4, -1, -1),
                   x.flatten()[::3], x[0, 0, 0], x[:0]]:
        result = torch.empty(source.numel(), dtype=source.dtype)
        for start in range(0, result.numel(), capacity):
            _copy_flat_slice(result[start:start + capacity], source, start)
        assert torch.equal(result, source.reshape(-1))


def _check_transfer(rank, group, src, device):
    expected = [
        torch.arange(221, dtype=torch.float32).reshape(13, 17).T,
        torch.arange(42, dtype=torch.float64)[::3], torch.tensor(9),
        torch.zeros((0, 3)), torch.tensor([True, False, True]),
        torch.arange(15, dtype=torch.bfloat16),
    ]
    for chunk_bytes in (32, 127, 1024):
        sizes = []
        broadcast = dist.broadcast

        def bounded(tensor, *args, **kwargs):
            sizes.append(tensor.numel() * tensor.element_size())
            return broadcast(tensor, *args, **kwargs)

        with patch.object(dist, 'broadcast', bounded):
            result = broadcast_checkpoint_tensors(
                expected if rank == src else None, [(v.shape, v.dtype) for v in expected],
                src=src, group=group, device=device, chunk_bytes=chunk_bytes,
            )
        assert sizes and max(sizes) <= chunk_bytes
        assert len(result) == len(expected)
        for actual, original in zip(result, expected):
            assert actual.device == device and actual.dtype == original.dtype
            assert torch.equal(actual.cpu(), original)


def _check_optimizer(rank, world, device):
    # Local optimizer offsets differ between ranks. Slot 2 has not been used,
    # while slot 3 is present but has no fields. Not all slots have a step.
    indexes = [rank * 10 + i for i in range(5)]
    fields = [
        {'step': torch.tensor(5.), 'exp_avg': torch.arange(6.).view(2, 3).T},
        {'momentum': torch.arange(9.), 'fp32_params': torch.ones(9)},
        None, {},
        {'exp_avg_sq': torch.ones(5), 'step': torch.tensor([3], dtype=torch.int64)},
    ]
    states = {idx: item for idx, item in zip(indexes, fields)
              if rank == 0 and item is not None}
    _broadcast_opt_state({'state': states}, indexes, 1, device=device)
    for idx, expected in zip(indexes, fields):
        if expected is None:
            assert idx not in states
            continue
        assert list(states[idx]) == list(expected)
        for key, value in expected.items():
            actual = states[idx][key]
            assert actual.device == device and actual.dtype == value.dtype
            assert torch.equal(actual.cpu(), value)

    # Half the ranks have an inactive stage. All ranks still create the same
    # stride groups and reach the next world collective in the same order.
    for active in (0, 1):
        local = indexes[:2] if rank % 2 == active else []
        state = {idx: {'step': torch.tensor(2.)} for idx in local if rank == active}
        _broadcast_opt_state({'state': state}, local, 2, device=device)
        if local:
            state[local[0]]['step'].add_(1)
            assert state[local[1]]['step'].item() == 2
        else:
            assert not state
    _broadcast_opt_state({'state': {}}, indexes, world, device=device)


def _check_mixed_residency(rank, device):
    # The receiver's fresh output is always contiguous. Only the source can
    # decide which slots can skip chunking, and the decision is per slot.
    capacity = DEFAULT_CHUNK_BYTES // 4
    host = torch.arange(capacity + 2, dtype=torch.float32).view(2, -1)
    resident = host.to(device)
    idx = 10 + rank
    fields = {'exp_avg': host, 'momentum': resident, 'exp_avg_sq': resident.T}
    state = {idx: fields} if rank == 0 else {}
    sizes = []
    broadcast = dist.broadcast

    def observe(tensor, *args, **kwargs):
        if tensor.dtype == torch.float32:
            sizes.append(tensor.numel())
        return broadcast(tensor, *args, **kwargs)

    with patch.object(dist, 'broadcast', observe):
        _broadcast_opt_state({'state': state}, [idx], 1, device=device)
    assert sizes == [capacity, 2, capacity + 2, capacity, 2]
    if rank == 0:
        assert state[idx]['momentum'] is resident
    for key, expected in fields.items():
        assert torch.equal(state[idx][key].cpu(), expected.cpu())


def _worker(rank, world, rendezvous, backend):
    torch.set_num_threads(1)
    cuda = backend == 'nccl'
    if cuda:
        torch.cuda.set_device(rank)
    # mp.spawn does not set the torchrun environment read by DeviceGroup.
    env = dict(TORCHELASTIC_RUN_ID='test', LOCAL_WORLD_SIZE=str(world),
               LOCAL_RANK=str(rank), GROUP_RANK='0')
    dist.init_process_group(backend, init_method=rendezvous, rank=rank,
                            world_size=world, timeout=timedelta(seconds=90))
    try:
        device = torch.device('cuda', rank) if cuda else torch.device('cpu')
        with patch.dict(os.environ, env) if cuda else mock_cube_env(rank, world):
            _check_transfer(rank, None, 0, device)
            _check_optimizer(rank, world, device)
            if cuda:
                # Reuse both staging slots and test a final partial chunk on
                # a non-default stream, starting with host and resident data.
                stream = torch.cuda.Stream()
                expected = torch.arange(3 * (DEFAULT_CHUNK_BYTES // 4) + 17, dtype=torch.float32)
                with torch.cuda.stream(stream):
                    _check_mixed_residency(rank, device)
                    for resident in (False, True):
                        src = expected.to(device) if resident else expected.clone()
                        actual, = broadcast_checkpoint_tensors(
                            [src] if rank == 0 else None, [(src.shape, src.dtype)],
                            src=0, group=None, device=device,
                        )
                        if not resident:
                            src.zero_()
                        assert torch.equal(actual.cpu(), expected)
    finally:
        dist.destroy_process_group()


def test_checkpoint_broadcast_gloo(tmp_path):
    mp.spawn(_worker, args=(4, (tmp_path / 'gloo').as_uri(), 'gloo'), nprocs=4)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two GPUs')
def test_checkpoint_broadcast_nccl(tmp_path):
    mp.spawn(_worker, args=(2, (tmp_path / 'nccl').as_uri(), 'nccl'), nprocs=2)
