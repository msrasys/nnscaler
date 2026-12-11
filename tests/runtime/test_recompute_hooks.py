#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import torch

from nnscaler.runtime.function import call_hook, checkpoint, in_recompute_replay


def test_checkpoint_replay_skips_hooks():
    calls = []

    def hook(tag):
        calls.append((tag, in_recompute_replay()))

    def region(x):
        call_hook(hook, 'region')
        return x.sin()

    x = torch.randn(4, requires_grad=True)
    y = checkpoint(region, x)
    assert calls == [('region', False)]
    y.sum().backward()
    # The replay in backward rebuilt the activations without calling the hook again.
    assert calls == [('region', False)]
    assert torch.allclose(x.grad, torch.cos(x.detach()))
    assert not in_recompute_replay()

    call_hook(hook, 'plain')
    assert calls[-1] == ('plain', False)


def test_checkpoint_replay_isolates_read_only_tensor_stat_hook():
    stats = []

    def stat_hook(t):
        stats.append(t.square().sum().item())

    def region(x):
        call_hook(stat_hook, x)
        return x.sin()

    x = torch.randn(4, requires_grad=True)
    y = checkpoint(region, x)
    y.sum().backward()
    assert len(stats) == 1
    assert torch.allclose(x.grad, torch.cos(x.detach()))

