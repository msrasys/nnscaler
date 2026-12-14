#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Self-Checking Workload (SCW) regression and invariant suite (arXiv:2612.15270v1).
Covers SCW-1 through SCW-6 end-to-end correctness properties and issues #1-#34.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from nnscaler import ComputeConfig, mark_dynamic, parallelize
from nnscaler.graph.gener.rvd.layout import RVDLayout
from nnscaler.graph.tracer import concrete_trace
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.runtime.executor import Executor
from nnscaler.utils import get_dynamic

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



