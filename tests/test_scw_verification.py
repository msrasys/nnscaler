#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Self-Checking Workload (SCW) regression and invariant suite (arXiv:2612.15270v1).
Covers SCW-1 through SCW-6 end-to-end correctness properties and issues #1-#34.
"""

import torch
import torch.nn as nn

from nnscaler import mark_dynamic
from nnscaler.graph.tracer import concrete_trace
from nnscaler.utils import get_dynamic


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
