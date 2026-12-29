# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip('flash_attn')

from nnscaler.customized_ops.ring_attention.varlen_utils import profile_cu_seqlens


@pytest.mark.parametrize('tokens, size, maximum, expected', [
    (8192, 3, 4096, [0, 4096, 8192]),
    (10, 4, SimpleNamespace(value=4), [0, 4, 7, 10]),
    (19, 2, None, [0, 19]),
    (2, 4, 1, [0, 1, 2, 2]),
])
def test_profile_cu_seqlens(tokens, size, maximum, expected):
    result = profile_cu_seqlens(tokens, (size,), maximum, 'cpu')
    assert result.dtype == torch.int32
    assert result.tolist() == expected


@pytest.mark.parametrize('shape', [(1,), (), (3, 1), (2,)])
def test_invalid_profile_shape(shape):
    with pytest.raises(ValueError):
        profile_cu_seqlens(8192, shape, 4096, 'cpu')


def test_varlen_profile_uses_separate_query_and_key_totals(monkeypatch):
    from nnscaler.customized_ops.ring_attention import (
        ring_attn_varlen, sliding_window_attn, zigzag_allgather_attn_varlen,
    )

    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    query = torch.empty(8, 2, 4)
    key = torch.empty(11, 1, 4)
    offsets = torch.empty(3, dtype=torch.int32)
    node = SimpleNamespace(inputs=lambda: (query, key, key, offsets, offsets, None),
                           kwargs={'max_seqlen_q': 4, 'max_seqlen_k': 6})
    for op in (ring_attn_varlen, sliding_window_attn, zigzag_allgather_attn_varlen):
        q, k, v, cu_q, cu_k, slopes = op.input_gen_fn(node)
        assert q.shape == query.shape and k.shape == v.shape == key.shape
        assert cu_q.tolist() == [0, 4, 8]
        assert cu_k.tolist() == [0, 6, 11]
        assert slopes is None

    # Only K exceeds the new bound. Its token count and limit are independent of Q.
    node.kwargs['max_seqlen_k'] = 5
    for op in (ring_attn_varlen, sliding_window_attn, zigzag_allgather_attn_varlen):
        with pytest.raises(ValueError, match='11 tokens in 2 sequences with max_seqlen=5'):
            op.input_gen_fn(node)


@pytest.mark.parametrize('dtype', [torch.bool, torch.float32])
def test_maybe_shuffle_profiles_packed_masks_and_activations(dtype, monkeypatch):
    from nnscaler.customized_ops.ring_attention.maybe_shuffle import input_gen_fn

    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    hidden = torch.empty((8192, 1), dtype=dtype, requires_grad=dtype == torch.float32)
    cu = torch.empty(3, dtype=torch.int32)
    values, offsets = input_gen_fn(SimpleNamespace(inputs=lambda: (hidden, cu)))
    assert values.dtype == dtype and values.shape == hidden.shape
    assert values.requires_grad == hidden.requires_grad
    assert offsets.dtype == cu.dtype and offsets.tolist() == [0, 4096, 8192]
