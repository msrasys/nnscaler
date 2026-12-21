#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import re

import pytest
import torch

import nnscaler
from nnscaler.runtime.function import check_fake_requires_grad


def scaled_matmul(x, w):
    return x @ w


def scaled_matmul_fake(x, w):
    return x.new_empty(x.shape[0], w.shape[1],
                       requires_grad=torch.is_grad_enabled() and (x.requires_grad or w.requires_grad))


nnscaler.register_op('b k^, k^ n -> b n', fake_fn=scaled_matmul_fake)(scaled_matmul)


class _CustomOpModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(4, 4))

    def forward(self, x):
        return scaled_matmul(x, self.w).sum()


def test_check_fake_requires_grad():
    x = torch.randn(2, 4, requires_grad=True)
    y = x * 2
    check_fake_requires_grad('op', (y,), (True,))
    # the fake said no gradient, but the real output requires one: gradients would be lost
    with pytest.raises(RuntimeError, match='fake_fn gave requires_grad=False'):
        check_fake_requires_grad('op', (y,), (False,))
    # the fake said gradient, but the real output has none
    with pytest.raises(RuntimeError, match='fake_fn gave requires_grad=True'):
        check_fake_requires_grad('op', (y.detach(),), (True,))
    # outputs never require grad under no_grad, so nothing is checked
    with torch.no_grad():
        check_fake_requires_grad('op', (x * 2,), (True,))
    # non-tensor outputs are ignored
    check_fake_requires_grad('op', (3,), (True,))
    # non-end2end forward inputs traced with autoset_requires_grad=True may have requires_grad=False at runtime
    x_nograd = torch.randn(2, 4, requires_grad=False)
    check_fake_requires_grad('op', (x_nograd * 2,), (True,), (x_nograd,))
    # when the runtime input actually requires grad, detached real outputs still raise
    with pytest.raises(RuntimeError, match='fake_fn gave requires_grad=True'):
        check_fake_requires_grad('op', (y.detach(),), (True,), (x,))


@pytest.mark.parametrize('inference_only', [False, True])
def test_fake_fn_check_is_emitted(tmp_path, inference_only):
    from nnscaler.parallel import ComputeConfig, parallelize

    parallelize(
        _CustomOpModel(), {'x': torch.randn(2, 4)}, 'dp',
        ComputeConfig(1, 1, trace_strategy='cpu', inference_only=inference_only),
        gen_savedir=tmp_path, load_module=False, broadcast_strategy='none',
    )
    code = next(tmp_path.rglob('gencode0.py')).read_text()
    checks = re.findall(r'check_fake_requires_grad\(\'[\w.]*scaled_matmul\', \(\w+,\), \(True,\)\)', code)
    # inference-only programs plan no gradients, so there is nothing to check
    assert len(checks) == (0 if inference_only else 1)
