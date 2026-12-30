# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler import register_op
from nnscaler.flags import CompileFlag
from nnscaler.graph.parser.converter import to_fx_graph

_fake_calls = []


def _fake_merge_patches(x, grid_thw):
    # The number of merged tokens is read from the grid values, not from any shape.
    tokens = sum((h // 2) * (w // 2) for _, h, w in grid_thw.tolist())
    _fake_calls.append((x.device.type, grid_thw.device.type))
    return x.new_empty(tokens, 4, x.shape[-1])


@register_op('?, ? -> ?', fake_fn=_fake_merge_patches)
def _merge_patches(x, grid_thw):
    """Average each video over time, then merge every 2x2 block of patches into one token."""
    merged, start = [], 0
    for t, h, w in grid_thw.tolist():
        frames = x[start:start + t * h * w].view(t, h // 2, 2, w // 2, 2, -1)
        merged.append(frames.permute(0, 1, 3, 2, 4, 5).mean(0).reshape((h // 2) * (w // 2), 4, -1))
        start += t * h * w
    return torch.cat(merged)


class _Model(torch.nn.Module):
    def forward(self, x, image, video):
        return _merge_patches(x, image), _merge_patches(x, video)


@pytest.mark.parametrize('strategy', ['cuda_run_cpu_offload', 'reuse_cache'])
def test_fake_runs_on_cpu_inputs_for_every_call(monkeypatch, strategy):
    monkeypatch.setattr(CompileFlag, 'trace_strategy', strategy)
    _fake_calls.clear()
    x = torch.ones(16, 8)
    # One 4x4 frame and two 2x4 frames: 16 patches each and identical tensor metadata,
    # but 4 and 2 merged tokens. A result reused by metadata would report 4 for both.
    image, video = torch.tensor([[1, 4, 4]]), torch.tensor([[2, 2, 4]])
    traced = to_fx_graph(_Model(), {'x': x, 'image': image, 'video': video})

    assert _fake_calls == [('cpu', 'cpu')] * 2
    shapes = [tuple(node.meta['tensor_meta'].shape) for node in traced.graph.nodes if node.target is _merge_patches]
    assert shapes == [tuple(out.shape) for out in _Model()(x, image, video)] == [(4, 4, 8), (2, 4, 8)]
