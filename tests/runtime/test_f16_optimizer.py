#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from pathlib import Path
import shutil

import torch
import pytest
import torch.distributed

from nnscaler.cli.trainer import Trainer
from tests.parallel_module.common import assert_close
from ..launch_torchrun import launch_torchrun


def trainer_worker(save_dir):
    save_dir = Path(save_dir)
    config_path = str(Path(__file__).with_name('test_f16_optimizer_trainer_args.yaml').resolve())
    gen_savedir = save_dir / 'gen'

    # train with normal mixed optimizer
    ckpt0_savedir = save_dir / 'ckpt0'
    trainer = Trainer([
        '-f', config_path,
        '--optimizer.type', 'nnscaler.runtime.f16_optimizer.MixedPrecisionAdam',
        '--gen_savedir', str(gen_savedir),
        '--checkpoint.save_dir', str(ckpt0_savedir),
    ])
    trainer.run()
    torch.distributed.barrier()

    # train with normal optimizer
    ckpt1_savedir = save_dir / 'ckpt1'
    trainer = Trainer([
        '-f', config_path,
        '--optimizer.type', 'torch.optim.Adam',
        '--gen_savedir', str(gen_savedir),
        '--checkpoint.save_dir', str(ckpt1_savedir),
    ])
    trainer.run()
    torch.distributed.barrier()

    if torch.distributed.get_rank() == 0:
        for i in range(2):
            x = torch.load(ckpt0_savedir / 'last' / f'{i}.ckpt', weights_only=False)
            y = torch.load(ckpt1_savedir / 'last' / f'{i}.ckpt', weights_only=False)
            # actually they are not close
            # assert_close(x['model'], y['model'])
            # assert_close(x['optimizer'], y['optimizer'])
            # assert_close(x['lr_scheduler'], y['lr_scheduler'])
            assert x['optimizer']['state'][0]['exp_avg'].dtype == torch.float32
            assert 'fp32_params' in x['optimizer']['state'][0]
            assert x['optimizer']['state'][0]['fp32_params'].dtype == torch.float32
            assert y['optimizer']['state'][0]['exp_avg'].dtype == torch.bfloat16
            assert 'fp32_params' not in y['optimizer']['state'][0]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_bf16(tmp_path):
    launch_torchrun(2, trainer_worker, tmp_path)


def _standalone_scale_and_skip_worker():
    import tempfile
    import types
    import nnscaler
    from nnscaler import ComputeConfig, build_optimizer, parallelize
    from nnscaler.runtime.f16_optimizer import MixedPrecisionAdamW
    from nnscaler.runtime.hybrid_optimizer import HybridOptConfig, HybridOptimizer, HybridSubOptConfig

    nnscaler.init()
    rank = torch.distributed.get_rank()
    torch.manual_seed(0)

    class _TwoLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(8, 8, bias=False)
            self.fc2 = torch.nn.Linear(8, 8, bias=False)

        def forward(self, data):
            return self.fc2(self.fc1(data['x'])).sum()

    def _cls_fn(name: str):
        return (0, 0) if 'fc1' in name else (1, 0)

    sample = {'x': torch.randn(4, 8, device=torch.cuda.current_device())}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        box = [str(root)]
        torch.distributed.broadcast_object_list(box, src=0)
        shared_dir = Path(box[0])

        # 1. Standalone MixedPrecisionAdamW outside Trainer:
        #    - scale_grads(0.0) zeroes both gnorm and weight update;
        #    - subsequent after_setup(trainer) is idempotent;
        #    - zero_grad() after an aborted scaled step resets `_multiply_factor` for the next step.
        pm = parallelize(
            _TwoLinear(), {'data': {'x': torch.randn(4, 8)}}, 'dp',
            ComputeConfig(1, 2, use_end2end=True),
            gen_savedir=shared_dir / 'standalone', instance_name='standalone',
            reuse='override' if rank == 0 else 'match',
        )
        pm.cuda()
        opt = build_optimizer(pm, MixedPrecisionAdamW, lr=0.1, weight_decay=0.0)
        opt.after_setup(types.SimpleNamespace(optimizer=opt))  # idempotency check

        w0 = [p.detach().clone() for p in pm.parameters()]
        pm.train_step([sample])
        opt.scale_grads(0.0)
        assert float(opt.clip_gnorm()) == 0.0
        opt.step()
        for p, p0 in zip(pm.parameters(), w0):
            assert torch.equal(p, p0)

        # Aborted step: scale_grads(0.0) followed by zero_grad() without step() must not freeze step 2
        opt.zero_grad()
        pm.train_step([sample])
        opt.scale_grads(0.0)
        opt.zero_grad()

        pm.train_step([sample])
        gnorm2 = float(opt.clip_gnorm())
        assert gnorm2 > 0.0
        opt.step()
        assert any(not torch.equal(p, p0) for p, p0 in zip(pm.parameters(), w0))

        # 2. HybridOptimizer([MixedPrecisionAdamW, AdamW]) outside Trainer:
        pm_h = parallelize(
            _TwoLinear(), {'data': {'x': torch.randn(4, 8)}}, 'dp',
            ComputeConfig(1, 2, use_end2end=True),
            gen_savedir=shared_dir / 'hybrid', instance_name='hybrid',
            reuse='override' if rank == 0 else 'match',
            build_module_buckets=False,
        )
        pm_h.cuda()
        hcfg = HybridOptConfig(optimizers=[
            HybridSubOptConfig(type=MixedPrecisionAdamW, options={'lr': 0.1, 'weight_decay': 0.0}),
            HybridSubOptConfig(type=torch.optim.AdamW, options={'lr': 0.1, 'weight_decay': 0.0}),
        ])
        hopt = build_optimizer(pm_h, HybridOptimizer, param_clss_fn=_cls_fn, config=hcfg)
        hopt.after_setup(types.SimpleNamespace(optimizer=hopt))  # idempotency check

        wh0 = [p.detach().clone() for p in pm_h.parameters()]
        pm_h.train_step([sample])
        hopt.scale_grads(0.0)
        assert float(hopt.clip_gnorm()) == 0.0
        hopt.step()
        for p, p0 in zip(pm_h.parameters(), wh0):
            assert torch.equal(p, p0)

        # Aborted step on HybridOptimizer must also reset `_multiply_factor` on all sub-optimizers
        hopt.zero_grad()
        pm_h.train_step([sample])
        hopt.scale_grads(0.0)
        hopt.zero_grad()

        pm_h.train_step([sample])
        assert float(hopt.clip_gnorm()) > 0.0
        hopt.step()
        assert all(not torch.equal(p, p0) for p, p0 in zip(pm_h.parameters(), wh0))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_mixed_precision_and_hybrid_scale_grads_outside_trainer():
    launch_torchrun(2, _standalone_scale_and_skip_worker)


def test_delayed_grad_scaling_contract_cpu():
    import types
    from nnscaler.runtime.f16_optimizer import MixedPrecisionAdamW
    from nnscaler.runtime.hybrid_optimizer import HybridOptConfig, HybridOptimizer, HybridSubOptConfig

    p1 = torch.nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.tensor([1.5, 0.5], dtype=torch.float32))
    hcfg = HybridOptConfig(optimizers=[
        HybridSubOptConfig(type=MixedPrecisionAdamW, options={'lr': 0.1, 'weight_decay': 0.0}),
        HybridSubOptConfig(type=torch.optim.AdamW, options={'lr': 0.1, 'weight_decay': 0.0}),
    ])
    hopt = HybridOptimizer([p1, p2], {p1: (0, 0), p2: (1, 0)}, hcfg)
    hopt.scale_grads = lambda scale: None
    hopt.clip_gnorm = lambda max_norm=None: torch.tensor(5.0)
    sync_needed = True
    hopt._sync_grad_required_fn = lambda: sync_needed
    hopt._bind_gradient_scaling(is_root=True)
    hopt.after_setup(types.SimpleNamespace(optimizer=hopt))  # idempotent re-entry

    # Pre-sync guard must reject scale_grads() before gradients are synchronized
    with pytest.raises(RuntimeError, match='after gradients are synchronized'):
        hopt.scale_grads(0.5)

    sync_needed = False
    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2)
    w1_init, w2_init = p1.detach().clone(), p2.detach().clone()

    # Zero scaling must suppress updates on BOTH MixedPrecisionAdamW and AdamW children
    hopt.scale_grads(0.0)
    assert float(hopt.clip_gnorm(1.0)) == 0.0
    hopt.step()
    assert torch.equal(p1, w1_init) and torch.equal(p2, w2_init)

    # Aborted step: scale_grads(0.0) + zero_grad() without step() must reset `_multiply_factor`
    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2)
    hopt.scale_grads(0.0)
    hopt.zero_grad()
    assert all(opt._multiply_factor == 1.0 for opt in hopt.optimizers)

    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2)
    assert float(hopt.clip_gnorm()) == 5.0
    hopt.step()
    assert not torch.equal(p1, w1_init) and not torch.equal(p2, w2_init)

