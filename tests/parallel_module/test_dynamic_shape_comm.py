#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

import nnscaler
from nnscaler import ComputeConfig, mark_dynamic, parallelize
from tests.launch_torchrun import launch_torchrun


@nnscaler.register_op('b s h^ -> b ? h^', data_dependent_shape=True)
def _mock_data_dep_trim(x: torch.Tensor) -> torch.Tensor:
    # Keep a data-dependent prefix of at least 1 token along dim 1.
    keep = max(1, int(x.shape[1]) - (int(x.abs().sum().item()) % 2))
    return x[:, :keep, :]


class _MiniLLMPP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 16)
        self.l1 = torch.nn.Linear(16, 16)
        self.l2 = torch.nn.Linear(16, 16)
        self.head = torch.nn.Linear(16, 64)

    def forward(self, samples):
        h = self.embed(samples['tokens'])
        h = F.relu(self.l1(h))
        h = F.relu(self.l2(h))
        logits = self.head(h)
        return F.cross_entropy(logits.view(-1, 64), samples['targets'].view(-1))


class _DataDepPP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(16, 16)
        self.l2 = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor):
        h = _mock_data_dep_trim(F.relu(self.l1(x)))
        out = self.l2(h)
        return out.sum()


def _worker_compile_time_pp(savedir: str, plan_ngpus: int, runtime_ngpus: int):
    nnscaler.init()
    rank = torch.distributed.get_rank()
    torch.manual_seed(42)
    ref = _MiniLLMPP().cuda()
    torch.manual_seed(42)
    mod = _MiniLLMPP()
    dummy = {
        'tokens': mark_dynamic(torch.randint(0, 64, (2, 8)), [0, 1]),
        'targets': mark_dynamic(torch.randint(0, 64, (2, 8)), [0, 1]),
    }
    m = parallelize(
        mod,
        {'samples': dummy},
        'pp',
        ComputeConfig(
            plan_ngpus=plan_ngpus,
            runtime_ngpus=runtime_ngpus,
            use_end2end=True,
            pas_config={'pipeline_nstages': plan_ngpus, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=savedir,
        load_module=True,
    ).cuda()

    # Every forward and backward PP MovePrim in _MiniLLMPP must resolve at compile time (no `None` shape args).
    if rank == 0:
        for root, _, files in os.walk(savedir):
            for fn in files:
                if fn.startswith('gencode') and fn.endswith('.py'):
                    code = open(os.path.join(root, fn)).read()
                    for line in code.splitlines():
                        if 'aexecute(model.adapter' in line:
                            assert 'None' not in line, (
                                f'Unexpected runtime shape fallback in {fn}: {line}'
                            )

    # Run train_step with two microbatches of distinct dynamic shapes (neither matching traced (2, 8)).
    torch.manual_seed(100)
    s0 = {
        'tokens': torch.randint(0, 64, (3, 12), device='cuda'),
        'targets': torch.randint(0, 64, (3, 12), device='cuda'),
    }
    s1 = {
        'tokens': torch.randint(0, 64, (1, 6), device='cuda'),
        'targets': torch.randint(0, 64, (1, 6), device='cuda'),
    }
    losses = m.train_step([s0, s1])
    ref.zero_grad()
    r0 = ref(s0)
    r0.backward()
    r1 = ref(s1)
    r1.backward()
    assert torch.allclose(losses[0], r0, atol=1e-4)
    assert torch.allclose(losses[1], r1, atol=1e-4)

    # Also test infer_step with another pair of dynamic shapes.
    s2 = {
        'tokens': torch.randint(0, 64, (2, 5), device='cuda'),
        'targets': torch.randint(0, 64, (2, 5), device='cuda'),
    }
    s3 = {
        'tokens': torch.randint(0, 64, (4, 7), device='cuda'),
        'targets': torch.randint(0, 64, (4, 7), device='cuda'),
    }
    with torch.no_grad():
        ilosses = m.infer_step([s2, s3])
        assert torch.allclose(ilosses[0], ref(s2), atol=1e-4)
        assert torch.allclose(ilosses[1], ref(s3), atol=1e-4)
    nnscaler.uninit()


def _worker_data_dep_pp(savedir: str, async_comm: bool):
    nnscaler.init()
    torch.manual_seed(7)
    ref = _DataDepPP().cuda()
    torch.manual_seed(7)
    m = parallelize(
        _DataDepPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2,
            runtime_ngpus=2,
            use_end2end=True,
            use_async_reducer=False,
            pas_config={
                'pipeline_nstages': 2,
                'pipeline_nmicros': 2,
                'pipeline_scheduler': '1f1b',
            },
        ),
        gen_savedir=savedir,
        load_module=True,
    ).cuda()
    torch.manual_seed(99)
    s0 = torch.randn(3, 11, 16, device='cuda')
    s1 = torch.randn(1, 5, 16, device='cuda')
    losses = m.train_step([s0, s1])
    ref.zero_grad()
    r0 = ref(s0)
    r0.backward()
    r1 = ref(s1)
    r1.backward()
    assert torch.allclose(losses[0], r0, atol=1e-4)
    assert torch.allclose(losses[1], r1, atol=1e-4)
    with torch.no_grad():
        ilosses = m.infer_step([s1, s0])
        assert torch.allclose(ilosses[0], ref(s1), atol=1e-4)
        assert torch.allclose(ilosses[1], ref(s0), atol=1e-4)
    nnscaler.uninit()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
def test_dynamic_shape_pp_compile_time_resolution_2gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(2, _worker_compile_time_pp, d, 2, 2)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='requires >= 4 GPUs')
def test_dynamic_shape_pp_dp_shared_code_4gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(4, _worker_compile_time_pp, d, 2, 4)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
def test_dynamic_shape_pp_runtime_shape_sync_fallback_2gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(2, _worker_data_dep_pp, d, False)
