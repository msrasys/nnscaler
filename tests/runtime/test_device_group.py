import os
import threading
import warnings
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.torch_version import TorchVersion

from nnscaler import init, uninit
from nnscaler.runtime.adapter.collectives import move
from nnscaler.runtime.device import DeviceGroup
from nnscaler.runtime.executor import AsyncCommHandler
from nnscaler.runtime.module import CubeModule

from ..launch_torchrun import launch_torchrun


def _batched_group_initialization_worker(mock_split):
    init()
    try:
        device = DeviceGroup()
        module = CubeModule()
        # The last pair overlaps both disjoint pairs and excludes ranks 0 and 3.
        ranks = [[0, 1], [2, 3], [1, 2], [1, 0], list(range(4))]
        version = TorchVersion('2.11.0') if mock_split else torch.__version__
        split_context = patch.object(dist, 'split_group', wraps=dist.split_group) if mock_split else nullcontext()
        with patch.object(torch, '__version__', version), split_context as split_group:
            # The VL-facing entry point initializes the same group cache used by the module.
            assert device.init_groups(ranks) is None
            groups = module.init_groups(ranks)
            if mock_split:
                assert split_group.call_count == 2
                assert split_group.call_args_list[0].kwargs['split_ranks'] == [[0, 1], [2, 3]]
                assert split_group.call_args_list[1].kwargs['split_ranks'] == [[1, 2]]
        assert groups[0] is groups[3]
        assert groups[-1] is None
        assert device.get_p2p_group(0, 1) is groups[0]
        for members, group in zip(ranks, groups):
            if device.rank in members:
                assert dist.get_world_size(group) == len(members)
                value = torch.tensor(float(device.rank), device='cuda')
                dist.all_reduce(value, group=group)
                assert value.item() == sum(members)
            else:
                assert group == dist.GroupMember.NON_GROUP_MEMBER
        cached = dict(device.groups)
        repeated = module.init_groups(ranks[::-1])
        assert all(group is previous for group, previous in zip(repeated, groups[::-1]))
        assert device.groups == cached
        assert device.get_groups([]) == []
    finally:
        uninit()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='lack of gpu devices')
@pytest.mark.parametrize('mock_split', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        torch.__version__ < (2, 5), reason='split_group requires PyTorch 2.5 or later'
    )),
])
def test_batched_group_initialization(mock_split):
    launch_torchrun(4, _batched_group_initialization_worker, mock_split)


def _dedicated_p2p_group_worker(mock_split):
    init()
    try:
        device = DeviceGroup()
        module = CubeModule()
        # (0, 1) and (2, 3) are disjoint and are created together; (1, 2) overlaps both.
        pairs = [(0, 1), (2, 3), (1, 2)]
        regular = dict(zip(pairs, module.init_groups([list(pair) for pair in pairs])))
        assert all(device.get_p2p_group(*pair) is regular[pair] for pair in pairs)
        version = TorchVersion('2.11.0') if mock_split else torch.__version__
        split_context = patch.object(dist, 'split_group', wraps=dist.split_group) if mock_split else nullcontext()
        with patch.object(torch, '__version__', version), split_context as split_group:
            # A reversed pair and a self pair declare nothing new.
            module.init_p2p_groups(pairs=[*pairs, (1, 0), (3, 3)])
            dedicated = {pair: device.get_p2p_group(*pair) for pair in pairs}
            module.init_p2p_groups(pairs=pairs)
            if mock_split:
                assert [call.kwargs['split_ranks'] for call in split_group.call_args_list] == [[[0, 1], [2, 3]]]
        assert all(device.get_p2p_group(*pair) is dedicated[pair] for pair in pairs)
        for (src, dst), group in dedicated.items():
            if device.rank not in (src, dst):
                assert group == dist.GroupMember.NON_GROUP_MEMBER
                continue
            assert group is not regular[(src, dst)] and dist.get_world_size(group) == 2
            assert device.get_p2p_group(dst, src) is group
            if device.rank == src:
                move(torch.tensor([10 * src + dst], device='cuda'), (1,), torch.int64, src=src, dst=dst)
            else:
                assert move(None, (1,), torch.int64, src=src, dst=dst).item() == 10 * src + dst
        dist.barrier()
        device.close()
        assert not device._p2p_groups
    finally:
        uninit()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='lack of gpu devices')
@pytest.mark.parametrize('mock_split', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        torch.__version__ < (2, 5), reason='split_group requires PyTorch 2.5 or later'
    )),
])
def test_dedicated_p2p_groups_on_nccl(mock_split):
    launch_torchrun(4, _dedicated_p2p_group_worker, mock_split)


def _async_p2p_beside_collective_worker():
    init()
    # Without a dedicated communicator this pattern deadlocks in NCCL;
    # fail fast instead of waiting for the group timeout.
    watchdog = threading.Timer(60, os._exit, args=(1,))
    watchdog.daemon = True
    watchdog.start()
    try:
        device = DeviceGroup()
        CubeModule().init_p2p_groups(pairs=[(0, 1)])
        size = 1 << 20
        reduced = torch.full((size,), float(device.rank + 1), device='cuda')
        # The receiver posts its receive before an asynchronous collective on WORLD,
        # the sender starts the collective first. The two orders must not block each other.
        if device.rank == 1:
            received = move(None, (size,), torch.float32, src=0, dst=1, async_op=True)
            work = dist.all_reduce(reduced, async_op=True)
            received = AsyncCommHandler().wait(received)
            work.wait()
            assert received[0].item() == 7.0
        else:
            work = dist.all_reduce(reduced, async_op=True)
            move(torch.full((size,), 7.0, device='cuda'), (size,), torch.float32, src=0, dst=1, async_op=True)
            work.wait()
            AsyncCommHandler().drain_sends()
        assert reduced[0].item() == 3.0
        dist.barrier()
        AsyncCommHandler().check_clear()
    finally:
        watchdog.cancel()
        uninit()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_async_p2p_does_not_block_behind_collective():
    launch_torchrun(2, _async_p2p_beside_collective_worker)


def _barrier_worker():
    init()

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                dist.barrier()

        # make sure there is no barrier() device warning
        # UserWarning: barrier(): using the device under current context. You can specify device_id in init_process_group to mute this warning.
        # return func(*args, **kwargs)
        barrier_warnings = [
            w for w in caught
            if issubclass(w.category, UserWarning)
            and 'barrier()' in str(w.message)
            and 'device_id' in str(w.message)
        ]
        assert len(barrier_warnings) == 0
    finally:
        uninit()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_barrier_warning():
    launch_torchrun(2, _barrier_worker)
