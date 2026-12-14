#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Self-Checking Workload (SCW) regression and invariant suite (arXiv:2612.15270v1).
Covers SCW-1 through SCW-6 end-to-end correctness properties and issues #1-#34.
"""

import copy
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import nnscaler
from nnscaler import (
    ComputeConfig,
    build_optimizer,
    deduped_state_dict,
    load_deduped_state_dict,
    load_from_rank_state_dicts,
    load_merged_state_dict,
    mark_dynamic,
    merge_state_dicts,
    parallelize,
)
from nnscaler.cli.loggers.tensorboard import TensorBoardLogger
from nnscaler.cli.serialization import Checkpointer
from nnscaler.cli.train_hook import AggregatedTrainHook
from nnscaler.cli.trainer import TrainStatus, Trainer
from nnscaler.cli.trainer_args import (
    CheckpointConfig,
    DataloaderConfig,
    DatasetConfig,
    LRSchedulerConfig,
    ModelConfig,
    OptimizerConfig,
    TrainerArgs,
)
from nnscaler.graph.gener.rvd.layout import RVDLayout
from nnscaler.graph.schedule.predefined import PredefinedSched
from nnscaler.graph.segment import IRSegment
from nnscaler.graph.tracer import concrete_trace
from nnscaler.integration.lightning.pytorch.strategy import NnScalerStrategy
from nnscaler.ir.operator import IRFwOperation
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.runtime.executor import Executor
from nnscaler.runtime.f16_optimizer import MixedPrecisionAdamW
from nnscaler.runtime.gnorm import calcuate_gnorm
from nnscaler.runtime.hybrid_optimizer import HybridLRScheduler, HybridOptimizer
from nnscaler.runtime.serialization import load as ns_load, save as ns_save
from nnscaler.utils import get_dynamic, nested_state_equal

from .launch_torchrun import launch_torchrun
from .utils import replace_all_device_with


def test_scw1_mark_dynamic_across_trace_strategies():
    class M(nn.Module):
        def forward(self, x):
            return x + 1

    x = torch.randn(4, 8)
    mark_dynamic(x, 0)
    strategies = ['cpu', 'meta'] + (['cuda'] if torch.cuda.is_available() else [])
    for strat in strategies:
        gm = concrete_trace(M(), {'x': x}, strategy=strat, use_operator_patch=False)
        ph = [n for n in gm.graph.nodes if n.op == 'placeholder'][0]
        assert get_dynamic(ph.meta['tensor_meta']) == {0}


@replace_all_device_with('cpu')
def test_scw1_lambda_patcher_and_scalar_reductions(tmp_path):
    class Mod(nn.Module):
        def __init__(self, f):
            super().__init__()
            self.p = nn.Parameter(torch.ones(1))
            self.act = lambda t: F.relu(t)
            self.f = f

        def forward(self, x):
            y = self.f(self.act(x * self.p))
            v = y.reshape(-1)
            return (
                y.mean(dim=(0, 1))
                + torch.norm(y, dim=(0, 1))
                + torch.max(v, dim=0)[0]
                + torch.min(v, dim=0)[0]
                + torch.any(v > 0, dim=0).float()
            )

    tup = ('fn', lambda z: torch.sin(z))
    parallelize(
        Mod(tup[1]),
        {'x': torch.randn(4, 4)},
        'dp',
        ComputeConfig(1, 1, trace_strategy='cpu'),
        gen_savedir=tmp_path,
        load_module=False,
    )


@replace_all_device_with('cpu')
def test_scw1_einsum_bmatmul_sdpa_gather_and_rvd_zero(tmp_path):
    class RichFrontendMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(6, 8))
            self.sq = nn.Parameter(torch.randn(6, 6))
            self.wb = nn.Parameter(torch.randn(1, 4, 8, 8))

        def forward(self, a, b_ell, q, k, v):
            c1 = torch.einsum('ij,jk->ik', a, self.w)
            c2 = torch.einsum('ij,jk', a, self.w)
            diag = torch.einsum('ii->i', self.sq)
            dot = torch.einsum('i,i', diag, diag)
            ell = torch.einsum('...ik,kj->...ij', b_ell, self.w)
            q2 = torch.matmul(q, self.wb)
            attn = F.scaled_dot_product_attention(q2, k, v)
            return c1.sum() + c2.sum() + dot + ell.sum() + attn.sum()

    parallelize(
        RichFrontendMod(),
        {
            'a': torch.randn(4, 6),
            'b_ell': torch.randn(2, 1, 4, 6),
            'q': torch.randn(2, 1, 6, 8),
            'k': torch.randn(1, 4, 10, 8),
            'v': torch.randn(1, 4, 10, 8),
        },
        'tp',
        ComputeConfig(2, 2, trace_strategy='cpu'),
        gen_savedir=tmp_path / 'rich',
        load_module=False,
    )

    # 14D Gather (>26 identifiers across input + index)
    class G14(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.ones(1))

        def forward(self, x, idx):
            return torch.gather(x * self.p, 0, idx)

    s = (2,) * 14
    parallelize(
        G14(),
        {'x': torch.randn(*s), 'idx': torch.zeros(*s, dtype=torch.long)},
        'dp',
        ComputeConfig(1, 1, trace_strategy='cpu'),
        gen_savedir=tmp_path / 'g14',
        load_module=False,
    )

    # Zero-sized RVDLayout.togrid
    ft = IRFullTensor((0, 8), name='empty', dtype=torch.float32)
    grid = RVDLayout.grid(ft, r=1, v=1, dims=(1, 2))
    subs = list(grid.mat.flatten())
    for i, st in enumerate(subs):
        st._device = (i,)
    assert RVDLayout.togrid(ft, subs).D == (1, 2)


def test_scw2_split_backward_direct_weight_and_pynode():
    class CustomLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return x @ w.t()

        @staticmethod
        def backward(ctx, go):
            x, w = ctx.saved_tensors
            return (go @ w if ctx.needs_input_grad[0] else None), (go.t() @ x if ctx.needs_input_grad[1] else None)

    w1 = nn.Parameter(torch.randn(3, 4))
    w2 = nn.Parameter(torch.randn(3, 3))
    p_direct = nn.Parameter(torch.tensor([2.5, -1.5]))
    x = torch.randn(2, 4, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_(True)
    w1_ref = nn.Parameter(w1.detach().clone())
    w2_ref = nn.Parameter(w2.detach().clone())
    p_ref = nn.Parameter(p_direct.detach().clone())
    o1_ref = CustomLinearFn.apply(CustomLinearFn.apply(x_ref, w1_ref) * 1.5, w2_ref)
    o2_ref = 3.0 * p_ref
    torch.autograd.backward([o1_ref, o2_ref], [torch.ones_like(o1_ref), torch.ones_like(o2_ref)])

    o1, o2 = Executor.fexecute(
        'scw_seg',
        lambda t: (CustomLinearFn.apply(CustomLinearFn.apply(t, w1) * 1.5, w2), 3.0 * p_direct),
        x,
        requires_grad=True,
    )
    dx = Executor.backward_input('scw_seg', (x,), (o1, o2), (torch.ones_like(o1), torch.ones_like(o2)), (w1, w2, p_direct))
    Executor.backward_weight('scw_seg', (w1, w2, p_direct))
    assert torch.allclose(dx, x_ref.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w1_ref.grad, atol=1e-5)
    assert torch.allclose(w2.grad, w2_ref.grad, atol=1e-5)
    assert torch.allclose(p_direct.grad, p_ref.grad, atol=1e-5)


@replace_all_device_with('cpu')
def test_scw2_frozen_stage_schedulers_and_1f1b_plus_tp_segments(tmp_path):
    class FrozenPrefixMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.f1 = nn.Linear(8, 8, bias=False)
            self.f2 = nn.Linear(8, 8, bias=False)
            self.f1.weight.requires_grad = False
            self.f2.weight.requires_grad = False
            self.h1 = nn.Linear(8, 8, bias=False)
            self.h2 = nn.Linear(8, 8, bias=False)

        def forward(self, data):
            return self.h2(self.h1(self.f2(self.f1(data)))).sum()

    for pol, sched, ngpus, nstages, nmicros in [
        ('pp', '1f1b', 2, 2, 2),
        ('pp', 'gpipe', 2, 2, 2),
        ('pp', '1f1b_plus', 2, 2, 2),
        ('hybrid', '1f1b_interleaved', 2, 4, 2),
        ('pp', 'chimera_direct', 4, 4, 2),
    ]:
        pas_cfg = {'pipeline_nmicros': nmicros, 'pipeline_nstages': nstages, 'pipeline_scheduler': sched}
        if sched == '1f1b_interleaved':
            pas_cfg['pipeline_size'] = 2
        parallelize(
            FrozenPrefixMod(),
            {'data': torch.randn(4, 8)},
            pol,
            ComputeConfig(ngpus, ngpus, use_end2end=True, trace_strategy='cpu', pas_config=pas_cfg),
            gen_savedir=tmp_path / sched,
            instance_name=sched,
            load_module=False,
        )

    def pas_lead_trail_tp(graph, cfg):
        fnodes = graph.select(ntype=IRFwOperation)
        dl = graph.select(ntype=nnscaler.ir.IRDataOperation)[0]
        graph.staging([fnodes[0], fnodes[1], fnodes[2], fnodes[4]])
        segs = [s for s in graph.select(ntype=IRSegment, flatten=False) if s.isfw()]
        for i, d_rep in enumerate(graph.replicate(dl, 2)):
            graph.assign(d_rep, i)
        for n in segs[0].nodes():
            for i, sub in enumerate(graph.partition(n, n.algorithm('dim'), idx=0, dim=0, num=2)):
                graph.assign(sub, i)
        for n in segs[1].nodes():
            graph.assign(n, 0)
        for n in segs[2].nodes():
            graph.assign(n, 1)
        for n in segs[3].nodes():
            for i, rep in enumerate(graph.replicate(n, 2)):
                graph.assign(rep, i)
        graph.bind_schedule(PredefinedSched.sched_1f1b_plus(graph, 2, 2))
        return graph

    class TrainableMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(8, 8, bias=False)
            self.l1 = nn.Linear(8, 8, bias=False)
            self.l2 = nn.Linear(8, 8, bias=False)
            self.l3 = nn.Linear(8, 8, bias=False)

        def forward(self, data):
            return self.l3(self.l2(self.l1(self.l0(data)))).sum()

    parallelize(
        TrainableMod(),
        {'data': torch.randn(4, 8)},
        pas_lead_trail_tp,
        ComputeConfig(2, 2, use_end2end=True, trace_strategy='cpu'),
        gen_savedir=tmp_path / 'lt_1f1b_plus',
        load_module=False,
    )


def test_scw3_4_5_6_helpers(tmp_path):
    norm, grads = calcuate_gnorm([], device=None)
    assert norm.item() == 0.0 and grads == []

    if torch.cuda.is_available():
        p1 = nn.Parameter(torch.tensor([2.0], dtype=torch.float16, device='cuda'))
        p2 = nn.Parameter(torch.tensor([5.0], dtype=torch.float16, device='cuda'))
        opt = MixedPrecisionAdamW(
            [{'params': [p1], 'weight_decay': 0.1}, {'params': [p2], 'weight_decay': 0.2}],
            lr=0.1,
        )
        p1.grad = torch.tensor([0.5], dtype=torch.float16, device='cuda')
        p2.grad = None
        opt.step()
        assert p2.item() == 5.0
        opt.load_state_dict(opt.state_dict())

    p_sgd = nn.Parameter(torch.tensor([1.0]))
    s_opt = torch.optim.SGD([{'params': [p_sgd], 'initial_lr': 0.1}], lr=0.1)
    ho = object.__new__(HybridOptimizer)
    ho.optimizers = [s_opt]
    ho.param_groups = s_opt.param_groups
    hs = HybridLRScheduler(
        ho,
        {'schedulers': [{'type': torch.optim.lr_scheduler.StepLR, 'options': {'step_size': 2, 'gamma': 0.5}}]},
        last_epoch=4,
    )
    assert hs.schedulers[0].last_epoch == 5

    # Checkpointer.copy_for_rank destination safety
    ckpt = Checkpointer(format='pt')
    last_dir = tmp_path / 'last'
    last_dir.mkdir()
    torch.save({'ok': 1}, last_dir / '0.ckpt')
    with pytest.raises(FileNotFoundError):
        ckpt.copy_for_rank(tmp_path / 'missing', last_dir, rank=0)
    assert (last_dir / '0.ckpt').exists()

    # Safetensors aliased cross-dtype view rejection (no silent dtype corruption) & OrderedDict._metadata preservation
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    f_alias = tmp_path / 'alias.safetensors'
    with pytest.raises(RuntimeError):
        ns_save({'f': x, 'i': x.view(torch.int32)}, f_alias, format='safetensors')

    bn_sd = nn.BatchNorm1d(4).state_dict()
    del bn_sd['num_batches_tracked']
    f_bn = tmp_path / 'bn.safetensors'
    ns_save(bn_sd, f_bn, format='safetensors')
    with pytest.raises(RuntimeError):
        nn.BatchNorm1d(4).load_state_dict(ns_load(f_bn, format='safetensors'), strict=True)

    assert nested_state_equal({'rng': torch.arange(8)}, {'rng': torch.arange(8)})
    with pytest.raises(ValueError):
        ComputeConfig(1, 1, use_zero=1, zero_ngroups=0)

    # TrainStatus.best_loss, TensorBoardLogger isolation, _expire_checkpoints, NnScalerStrategy pre-init
    assert asdict(TrainStatus(best_loss=0.5, finished_train_steps=3)) == {'best_loss': 0.5, 'finished_train_steps': 3}

    d1, d2 = tmp_path / 'tb1', tmp_path / 'tb2'
    tb1 = TensorBoardLogger('exp', str(d1)); tb1.setup({}); tb1.log_metrics({'loss': 1.0}, step=0, tag='train'); tb1.finalize()
    tb2 = TensorBoardLogger('exp', str(d2)); tb2.setup({}); tb2.log_metrics({'loss': 2.0}, step=0, tag='train'); tb2.finalize()
    assert len(list(d2.rglob('*tfevents*'))) > 0

    ck_root = tmp_path / 'prune'
    (ck_root / '0000-0001').mkdir(parents=True); (ck_root / '0000-0001' / '0.ckpt').write_bytes(b'1')
    (ck_root / '0000-0002').mkdir(parents=True); (ck_root / '0000-0002' / '0.ckpt').write_bytes(b'2')
    (ck_root / 'notes').mkdir()
    (ck_root / 'notes-0000').mkdir(); (ck_root / 'notes-0000' / 'keep.txt').write_text('ok')
    dummy_tr = object.__new__(Trainer)
    dummy_tr.checkpointer = Checkpointer()
    dummy_tr.hook = AggregatedTrainHook([])
    dummy_tr.train_args = type('A', (), {'checkpoint': type('C', (), {'save_dir': ck_root, 'keep_last_n_checkpoints': 1})()})()
    Trainer._expire_checkpoints(dummy_tr)
    assert not (ck_root / '0000-0001').exists()
    assert (ck_root / '0000-0002').exists()
    assert (ck_root / 'notes').exists()
    assert (ck_root / 'notes-0000' / 'keep.txt').exists()

    strat = NnScalerStrategy(compute_config=ComputeConfig(1, 1, use_end2end=True), pas_policy='dp')
    assert strat.broadcast('x') == 'x'
    assert torch.equal(strat.reduce(torch.tensor([1.0])), torch.tensor([1.0]))


def _scw_4gpu_zero3_and_tied_zb_worker(tmp_path):
    nnscaler.init()
    torch.manual_seed(2026)

    class OddShapesMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.s1 = nn.Parameter(torch.tensor([2.5]))
            self.s2 = nn.Parameter(torch.tensor([1.2, -0.8]))
            self.s3 = nn.Parameter(torch.tensor([0.5, -1.5, 2.0]))
            self.s5 = nn.Parameter(torch.randn(5))
            self.fc = nn.Linear(8, 8, bias=True)

        def forward(self, data):
            h = self.fc(data) * self.s1
            return h.sum() + h[:, :2].sum() * self.s2.sum() + h[:, :3].sum() * self.s3.sum() + h[:, :5].sum() * self.s5.sum()

    fresh = OddShapesMod().cuda()
    for p in fresh.parameters():
        dist.broadcast(p.data, src=0)
    init_sd = {k: v.cpu().clone() for k, v in fresh.state_dict().items()}

    x1 = torch.randn(4, 8, device='cuda')
    x2 = torch.randn(4, 8, device='cuda')
    dist.broadcast(x1, src=0)
    dist.broadcast(x2, src=0)

    opt_ref = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    opt_ref.zero_grad()
    loss_r1 = fresh(x1)
    loss_r1.backward()
    gn_r1 = torch.nn.utils.clip_grad_norm_(fresh.parameters(), 10.0)
    opt_ref.step()

    pm_z3 = parallelize(
        OddShapesMod(),
        {'data': x1.cpu()},
        'dp',
        ComputeConfig(1, 4, use_end2end=True, use_zero=3),
        gen_savedir=tmp_path / 'z3_4',
        reuse='override' if dist.get_rank() == 0 else 'match',
    )
    pm_z3.cuda()
    load_merged_state_dict(pm_z3, init_sd)
    opt_z3 = build_optimizer(pm_z3, torch.optim.AdamW, lr=1e-2)

    loss_z1 = pm_z3.train_step([x1], scale_fn=lambda l: l * 0.25)[0]
    pm_z3.sync_grad()
    gn_z1 = pm_z3.clip_gnorm(10.0)[0]
    opt_z3.step()

    assert torch.allclose(loss_z1.cuda(), loss_r1, atol=1e-4)
    assert torch.allclose(gn_z1.cpu(), gn_r1.cpu(), atol=1e-4)

    msds, osds = [None] * 4, [None] * 4
    dist.all_gather_object(msds, pm_z3.state_dict())
    dist.all_gather_object(osds, opt_z3.state_dict())
    merged_m, _ = merge_state_dicts(msds, osds)
    for k, v in fresh.state_dict().items():
        assert torch.allclose(merged_m[k].cuda(), v, atol=1e-4)

    # Direct resharding to TP=2 x DP=2 ZeRO-1
    pm_td = parallelize(
        OddShapesMod(),
        {'data': x1.cpu()},
        'tp',
        ComputeConfig(2, 4, use_end2end=True, use_zero=1),
        gen_savedir=tmp_path / 'td_4',
        reuse='override' if dist.get_rank() == 0 else 'match',
    )
    pm_td.cuda()
    opt_td = build_optimizer(pm_td, torch.optim.AdamW, lr=1e-2)
    load_from_rank_state_dicts(pm_td, msds, opt_td, osds)

    opt_ref.zero_grad()
    loss_r2 = fresh(x2)
    loss_r2.backward()
    opt_ref.step()

    loss_td2 = pm_td.train_step([x2])[0]
    opt_td.step()
    assert torch.allclose(loss_td2.cuda(), loss_r2, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='requires 4 GPUs')
def test_scw_4gpu_zero3_odd_shapes_and_reshard(tmp_path):
    launch_torchrun(4, _scw_4gpu_zero3_and_tied_zb_worker, tmp_path)
