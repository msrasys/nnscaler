# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import nnscaler
from nnscaler.runtime.hybrid_optimizer import HybridOptConfig, HybridSubOptConfig
from .common import assert_equal
from .test_gencode_pipeline import PPModule1, pp_pas
from .test_hybrid_checkpoint_layout import _step
from ..utils import mock_cube_env, replace_all_device_with


def _build_optimizer(model, swap=False):
    def classify(name):
        index = int(name.split('.')[1])
        return (index % 2) ^ int(swap and index >= 2), 0

    return nnscaler.build_optimizer(
        model, nnscaler.HybridOptimizer, param_clss_fn=classify,
        config=HybridOptConfig(optimizers=[
            HybridSubOptConfig(type=torch.optim.Adam),
            HybridSubOptConfig(type=torch.optim.AdamW),
        ]),
    )


def _check_broadcast(rank, directory):
    source = nnscaler.parallelize(
        PPModule1(dim=4, nlayers=4), {'data': torch.ones(2, 4)}, pp_pas,
        nnscaler.ComputeConfig(2, 2, trace_strategy='cpu', use_end2end=True, pas_config={
            'pipeline_nmicros': 2, 'pipeline_nstages': 2, 'pipeline_scheduler': '1f1b',
        }),
        gen_savedir=directory, build_module_buckets=False,
    )
    src_opt = _build_optimizer(source)
    _step(source, src_opt)
    shards = [None, None] if rank == 0 else None
    dist.gather_object((source.state_dict(), src_opt.state_dict()), shards, dst=0)
    if rank == 0:
        models, optimizers = zip(*shards)
        model, opt = nnscaler.merge_state_dicts(list(models), list(optimizers))
    else:
        model = opt = None

    # The source owns layers 0 and 1. Only the receiving stage changes
    # which optimizer owns layers 2 and 3, preserving both child counts.
    for swap in (False, True):
        target = type(source)(build_buckets=False)
        dst_opt = _build_optimizer(target, swap)
        assert (src_opt._param_routes != dst_opt._param_routes) == (swap and rank == 1)
        with patch('torch.cuda.current_device', return_value='cpu'):
            if swap:
                with pytest.raises(ValueError, match='Hybrid.*layout'):
                    nnscaler.trimmed_broadcast_merged_state_dict(target, model, dst_opt, opt, device='cpu')
            else:
                local_model, local_opt = nnscaler.trimmed_broadcast_merged_state_dict(
                    target, model, dst_opt, opt, device='cpu')
                nnscaler.load_sharded_state_dict(target, local_model, dst_opt, local_opt, device='cpu')
                assert_equal(source.state_dict(), target.state_dict())
                assert_equal(src_opt.state_dict(), dst_opt.state_dict())


def _broadcast_worker(rank, directory):
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=timedelta(seconds=45),
                            init_method=(directory / 'gloo').as_uri())
    try:
        with replace_all_device_with('cpu', force=True, mock_is_cuda=False), mock_cube_env(rank, 2):
            _check_broadcast(rank, directory)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo unavailable')
def test_hybrid_trimmed_broadcast_checks_receiver_routes(tmp_path):
    torch.multiprocessing.spawn(_broadcast_worker, args=(tmp_path,), nprocs=2)
