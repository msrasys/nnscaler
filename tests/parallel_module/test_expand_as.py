#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from nnscaler import parallelize, ComputeConfig, mark_dynamic
from nnscaler.parallel import merge_state_dicts
from nnscaler.policies import OpPlan, OpPartition, get_pas_ops
from tests.launch_torchrun import launch_torchrun, clone_to_cpu_recursively
from tests.utils import clear_dir_on_rank0, init_random, PYTEST_RUN_ID
from tests.parallel_module.common import init_distributed


class ExpandAsModel(nn.Module):
    def __init__(self, shape_only: bool):
        super().__init__()
        self.shape_only = shape_only
        self.l0 = nn.Linear(32, 32)
        self.l1 = nn.Linear(32, 32)
        self.w = nn.Parameter(torch.randn(1, 1, 32))

    def forward(self, sample):
        x = self.l0(sample['x'])
        # with shape_only, x is only used for its shape and gets no gradient
        y = self.l1(sample['x']) if self.shape_only else x
        return (y * self.w.expand_as(x)).sum()


def seq_policy(graph, cfg):
    # partition everything on the dynamic seq dim, including `other` of expand_as
    for node in get_pas_ops(graph):
        if node.signature in ('torch.nn.functional.linear', 'torch.mul', 'torch.sum'):
            yield OpPlan(node, partition=OpPartition(input=0, dim=1))
        elif node.signature == 'torch.Tensor.expand_as':
            yield OpPlan(node, partition=OpPartition(input=1, dim=1))
        else:
            yield OpPlan(node)


_SHAPES = [[(3, 10, 32), (1, 14, 32)], [(2, 4, 32), (4, 8, 32)]]


def _make_samples():
    g = torch.Generator(device='cpu').manual_seed(0)
    return [[{'x': torch.randn(*s, generator=g, device='cpu')} for s in shapes] for shapes in _SHAPES]


def _baseline(shape_only):
    init_random()
    model = ExpandAsModel(shape_only).cuda()
    losses = []
    for samples in _make_samples():
        model.zero_grad()
        step_losses = []
        for s in samples:
            loss = model({'x': s['x'].cuda()})
            loss.backward()
            step_losses.append(loss.detach().cpu())
        losses.append(step_losses)
    grads = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
    return losses, grads


def _worker(shape_only):
    init_distributed()
    torch.set_float32_matmul_precision('highest')
    ref_losses, _ = _baseline(shape_only)
    init_random()
    dummy_input = {'sample': {'x': mark_dynamic(torch.randn(2, 6, 32, device='cpu'), [0, 1])}}
    with clear_dir_on_rank0(Path(tempfile.gettempdir()) / f'test_expand_as_{shape_only}_{PYTEST_RUN_ID}') as tempdir:
        pmodel = parallelize(
            ExpandAsModel(shape_only), dummy_input, seq_policy, ComputeConfig(2, 2, use_end2end=True),
            gen_savedir=tempdir, load_module=True,
        ).cuda()
        # expand_as runs on the local shards of `other`, no gather is needed to read its shape
        code = next(Path(tempdir).rglob('gencode0.py')).read_text()
        assert 'torch.Tensor.expand_as(' in code
        assert 'all_gather' not in code and 'torch.Tensor.size(' not in code
        for samples, ref in zip(_make_samples(), ref_losses):
            # zero_grad only clears parameters in reducers
            for p in pmodel.parameters():
                p.grad = None
            pmodel.zero_grad()
            losses = pmodel.train_step([{'x': s['x'].cuda()} for s in samples])
            for got, expected in zip(losses, ref):
                assert torch.allclose(got.detach().cpu(), expected, atol=1e-4, rtol=1e-4)
        grads = {n: p.grad for n, p in pmodel.named_parameters() if p.grad is not None}
        pmodel._add_extra_state(grads, '')
        return clone_to_cpu_recursively(grads)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
@pytest.mark.parametrize('shape_only', [False, True])
def test_expand_as_partitioned_other(shape_only):
    torch.set_float32_matmul_precision('highest')
    results = launch_torchrun(2, _worker, shape_only)
    merged, _ = merge_state_dicts([results[r] for r in range(2)])
    with torch.device('cuda:0'):
        _, ref_grads = _baseline(shape_only)
    for name, expected in ref_grads.items():
        torch.testing.assert_close(merged[name], expected, atol=1e-4, rtol=1e-4)
    # the parameters producing a shape-only `other` get zero gradients (None in eager)
    for name in set(merged) - set(ref_grads):
        assert shape_only and name.startswith('l0.')
        assert torch.count_nonzero(merged[name]) == 0
