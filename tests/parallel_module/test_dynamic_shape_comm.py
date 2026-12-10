#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

import nnscaler
from nnscaler import ComputeConfig, mark_dynamic, parallelize
from nnscaler.cli import scale_unit_parallelism
from nnscaler.flags import CompileFlag
from tests.launch_torchrun import launch_torchrun
from tests.utils import replace_all_device_with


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


class _TensorPP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(16, 16)
        self.l2 = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.l1(x))
        return self.l2(h).sum()


class _ScaleUnitPP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(16, 16)
        self.l2 = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.l1(x))
        h = scale_unit_parallelism.dp_scale_unit_chunk(h, 2, 2, dim=1)
        h = scale_unit_parallelism.dp_scale_unit_all_gather(h, 2, 2, dim=1)
        h = scale_unit_parallelism.ep_scale_unit_chunk(h, 2, 2, dim=1)
        h = scale_unit_parallelism.ep_scale_unit_all_gather(h, 2, 2, dim=1)
        return self.l2(h).sum()


class _DataDepPP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(16, 16)
        self.l2 = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor):
        h = _mock_data_dep_trim(F.relu(self.l1(x)))
        out = self.l2(h)
        return out.sum()


def _assert_grads_close(m, ref, scale: int = 1, atol: float = 1e-4):
    m.sync_grad()
    ref_params = dict(ref.named_parameters())
    checked = 0
    for attr_name, param in m.named_parameters():
        meta = m.fullmap[attr_name]
        assert param.grad is not None, f'missing grad for {meta.orig_name}'
        torch.testing.assert_close(param.grad, ref_params[meta.orig_name].grad * scale, atol=atol, rtol=1e-4)
        checked += 1
    assert checked > 0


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
    _assert_grads_close(m, ref, scale=runtime_ngpus // plan_ngpus)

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


def _worker_tensor_pp(savedir: str):
    nnscaler.init()
    rank = torch.distributed.get_rank()
    torch.manual_seed(11)
    ref = _TensorPP().cuda()
    torch.manual_seed(11)
    m = parallelize(
        _TensorPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2,
            runtime_ngpus=2,
            use_end2end=True,
            pas_config={'pipeline_nstages': 2, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=savedir,
        load_module=True,
    ).cuda()
    if rank == 0:
        for root, _, files in os.walk(savedir):
            for fn in files:
                if fn.startswith('gencode') and fn.endswith('.py'):
                    code = open(os.path.join(root, fn)).read()
                    for line in code.splitlines():
                        if 'aexecute(model.adapter' in line:
                            assert 'None' not in line, f'Unexpected runtime shape fallback in {fn}: {line}'
    torch.manual_seed(200)
    s0 = torch.randn(3, 10, 16, device='cuda')
    s1 = torch.randn(1, 5, 16, device='cuda')
    losses = m.train_step([s0, s1])
    ref.zero_grad()
    r0 = ref(s0)
    r0.backward()
    r1 = ref(s1)
    r1.backward()
    assert torch.allclose(losses[0], r0, atol=1e-4)
    assert torch.allclose(losses[1], r1, atol=1e-4)
    _assert_grads_close(m, ref)
    with torch.no_grad():
        ilosses = m.infer_step([s1, s0])
        assert torch.allclose(ilosses[0], ref(s1), atol=1e-4)
        assert torch.allclose(ilosses[1], ref(s0), atol=1e-4)
    nnscaler.uninit()


def _worker_data_dep_pp(savedir: str, async_comm: bool):
    prev_async = CompileFlag.async_comm
    CompileFlag.async_comm = async_comm
    try:
        nnscaler.init()
        rank = torch.distributed.get_rank()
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
        if rank == 0:
            found_fallback = False
            for root, _, files in os.walk(savedir):
                for fn in files:
                    if fn.startswith('gencode') and fn.endswith('.py'):
                        code = open(os.path.join(root, fn)).read()
                        if any('aexecute(model.adapter' in ln and '(None,' in ln for ln in code.splitlines()):
                            found_fallback = True
            assert found_fallback, 'Expected runtime shape sync fallback `(None, ...)` for data_dependent_shape op'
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
        _assert_grads_close(m, ref)
        with torch.no_grad():
            ilosses = m.infer_step([s1, s0])
            assert torch.allclose(ilosses[0], ref(s1), atol=1e-4)
            assert torch.allclose(ilosses[1], ref(s0), atol=1e-4)
        nnscaler.uninit()
    finally:
        CompileFlag.async_comm = prev_async


@replace_all_device_with('cpu')
def test_dynamic_shape_pp_compile_only_cpu(tmp_path):
    """CPU-only compile-time checks (runs on GPU-less CI) for saved shapes, scale-unit ops, and fallback."""
    # 1. Plain-tensor PP saves `<var>_shape = <var>.shape` before `del` and resolves 100% at compile time.
    d1 = tmp_path / 'tensor_pp'
    parallelize(
        _TensorPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2, runtime_ngpus=2, use_end2end=True,
            pas_config={'pipeline_nstages': 2, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=str(d1),
        load_module=False,
    )
    gencodes1 = [p.read_text() for p in sorted(d1.rglob('gencode*.py'))]
    assert len(gencodes1) == 2
    assert any('_shape = ' in code and '.shape' in code for code in gencodes1)
    for code in gencodes1:
        for line in code.splitlines():
            if 'aexecute(model.adapter' in line:
                assert 'None' not in line, f'Unexpected fallback in plain-tensor PP: {line}'

    # 2. scale_unit_parallelism ops with `shape_fn` preserve tracks across PP+DP so comm resolves at compile time.
    d2 = tmp_path / 'scale_unit_pp'
    parallelize(
        _ScaleUnitPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2, runtime_ngpus=4, use_end2end=True,
            pas_config={'pipeline_nstages': 2, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=str(d2),
        load_module=False,
    )
    gencodes2 = [p.read_text() for p in sorted(d2.rglob('gencode*.py'))]
    assert len(gencodes2) == 2
    for code in gencodes2:
        for line in code.splitlines():
            if 'aexecute(model.adapter' in line:
                assert 'None' not in line, f'Unexpected fallback in scale_unit PP: {line}'

    # 3. data_dependent_shape op falls back to `(None, ...)` on forward while backward stays compile-time resolved.
    d3 = tmp_path / 'data_dep_pp'
    parallelize(
        _DataDepPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2, runtime_ngpus=2, use_end2end=True,
            pas_config={'pipeline_nstages': 2, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=str(d3),
        load_module=False,
    )
    gencodes3 = [p.read_text() for p in sorted(d3.rglob('gencode*.py'))]
    assert any(
        'aexecute(model.adapter' in ln and '(None,' in ln
        for code in gencodes3 for ln in code.splitlines()
    )

    # 4. `trace_strategy='meta'` must preserve `mark_dynamic` across dummy-input placement.
    d4 = tmp_path / 'meta_pp'
    parallelize(
        _TensorPP(),
        {'x': mark_dynamic(torch.randn(2, 8, 16), [0, 1])},
        'pp',
        ComputeConfig(
            plan_ngpus=2, runtime_ngpus=2, use_end2end=True, trace_strategy='meta',
            param_init_strategy='shard',
            pas_config={'pipeline_nstages': 2, 'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'},
        ),
        gen_savedir=str(d4),
        load_module=False,
    )
    gencodes4 = [p.read_text() for p in sorted(d4.rglob('gencode*.py'))]
    assert any('_shape = ' in code and '.shape' in code for code in gencodes4)
    assert any(
        'aexecute(model.adapter' in ln and '_shape[' in ln and 'None' not in ln
        for code in gencodes4 for ln in code.splitlines()
    )


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
def test_dynamic_shape_pp_compile_time_resolution_2gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(2, _worker_compile_time_pp, d, 2, 2)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
def test_dynamic_shape_tensor_pp_saved_shape_2gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(2, _worker_tensor_pp, d)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason='requires >= 4 GPUs')
def test_dynamic_shape_pp_dp_shared_code_4gpu():
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(4, _worker_compile_time_pp, d, 2, 4)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='requires >= 2 GPUs')
@pytest.mark.parametrize('async_comm', [False, True])
def test_dynamic_shape_pp_runtime_shape_sync_fallback_2gpu(async_comm):
    with tempfile.TemporaryDirectory() as d:
        launch_torchrun(2, _worker_data_dep_pp, d, async_comm)
