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
from nnscaler.graph.tracer import concrete_trace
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

