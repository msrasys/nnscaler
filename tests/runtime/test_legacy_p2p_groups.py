# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nnscaler.runtime import device as runtime_device
from nnscaler.runtime.adapter.collectives import move
from nnscaler.runtime.module import CubeModule


def _p2p_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=30))
    # Initialize the real runtime group manager on a CPU-only process group.
    # CUDA setup is unrelated to subgroup creation/transport.
    device = object.__new__(runtime_device._DeviceGroup)
    device.rank = rank
    device.world_size = world
    device.groups = {'1' * world: None}
    device._p2p_groups = {}
    device._is_pg_initer = False
    try:
        pairs = [(r, r + world // 2) for r in range(world // 2)]
        src = rank % (world // 2)
        dst = src + world // 2
        with patch.object(runtime_device, '_instance', device), patch('torch.cuda.current_device', return_value='cpu'):
            module = CubeModule()
            module.init_groups([list(p) for p in pairs])
            regular = device.get_group([src, dst])
            assert device.get_p2p_group(dst, src) is regular
            declared = pairs + ([(0, 1)] if world > 2 else [])
            module.init_p2p_groups(pairs=[*declared[::-1], tuple(reversed(pairs[0])), (0, 0)])
            dedicated = device.get_p2p_group(src, dst)
            assert dedicated is not None and dedicated is not regular
            assert device.get_p2p_group(dst, src) is dedicated
            module.init_p2p_groups(pairs=pairs)
            assert device.get_p2p_group(src, dst) is dedicated
            if world > 2:
                assert device.get_p2p_group(0, 3) is None
            assert dist.get_world_size(dedicated) == 2
            # Reverse the order of the two receives. Reusing the collective's
            # communicator for the pipeline send would swap the payloads.
            if rank == src:
                a = torch.tensor([src + 1])
                b = torch.tensor([src + 7])
                normal_send = dist.isend(a, dst=dst, group=regular)
                move(b, (1,), b.dtype, src=src, dst=dst)
                normal_send.wait()
                reply = move(None, (1,), torch.int64, src=dst, dst=src)
                assert reply.item() == 100 + src
            else:
                received = move(None, (1,), torch.int64, src=src, dst=dst)
                assert received.item() == src + 7
                a = torch.empty(1, dtype=torch.int64)
                dist.recv(a, src=src, group=regular)
                assert a.item() == src + 1
                move(torch.tensor([100 + src]), (1,), torch.int64, src=dst, dst=src)
            dist.barrier()
            device.close()
            assert not device._p2p_groups and device.get_p2p_group(src, dst) is regular
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo unavailable')
@pytest.mark.parametrize('world', [2, 4])
def test_legacy_pipeline_p2p_uses_separate_groups(tmp_path, world):
    mp.start_processes(_p2p_worker, args=(world, (tmp_path / 'rdzv').as_uri()), nprocs=world,
                       start_method='spawn', join=True)
