# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from unittest.mock import Mock

import pytest
import torch

from nnscaler.flags import RuntimeFlag
from nnscaler.runtime.adapter.reducer import Reducer
from tests.utils import mock_reducer_env


def _bucket(zero, *, segments=1, asynchronous=True):
    reducer = Reducer([0, 1], zero=zero, async_op=asynchronous)
    x, y = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    reducer.add_param(x, num_segments=segments)
    reducer.add_param(y)
    reducer.build_buckets()
    bucket, = reducer.buckets
    return reducer, bucket, x, y


@pytest.mark.parametrize('zero', [0, 1])
@pytest.mark.parametrize('mode', ['default', 'uniform', 'scheduled', 'shared'])
@mock_reducer_env(0, 2)
def test_async_excess_rejected_before_accumulation(monkeypatch, zero, mode):
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', False)
    segments = 2 if mode == 'shared' else 1
    reducer, bucket, x, y = _bucket(zero, segments=segments)
    launch = Mock()
    monkeypatch.setattr(bucket, '_launch_async_reduce', launch)
    if mode == 'scheduled':
        reducer.set_async_grad_expected_counts({x: 3, y: 1})
        expected = 3
    else:
        reducer.grad_accumulation_steps = 0 if mode == 'default' else 2
        expected = (reducer.grad_accumulation_steps or 1) * segments

    for _ in range(expected):
        x.sum().backward()
    before = bucket._contiguous_grads.clone()
    seen = bucket._seen_grad_counts.copy()
    with pytest.raises(RuntimeError, match='more async reducer gradient contributions'):
        x.sum().backward()
    assert torch.equal(before, bucket._contiguous_grads)
    assert bucket._async_param_cnt == expected
    assert bucket._seen_grad_counts == seen
    launch.assert_not_called()


@pytest.mark.parametrize('scheduled', [False, True])
@mock_reducer_env(0, 2)
def test_async_skip_accumulates_without_consuming_quota(monkeypatch, scheduled):
    reducer, bucket, x, y = _bucket(0, segments=2)
    launch = Mock()
    monkeypatch.setattr(bucket, '_launch_async_reduce', launch)
    if scheduled:
        reducer.set_async_grad_expected_counts({x: 1, y: 1})
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', True)
    for _ in range(3):
        x.sum().backward()
    assert not bucket._seen_grad_counts
    assert bucket._async_param_cnt == 0
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', False)
    for _ in range(1 if scheduled else 2):
        x.sum().backward()
    launch.assert_not_called()
    y.sum().backward()
    launch.assert_called_once_with()
    offset = bucket._pofset[x]
    assert bucket._contiguous_grads[offset].item() == (4 if scheduled else 5)

    # An ordered launch can have no handle yet. Skipping reduction must
    # still protect the ready bucket against further writes.
    before = bucket._contiguous_grads.clone()
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', True)
    with pytest.raises(RuntimeError, match='bucket was ready'):
        y.sum().backward()
    assert torch.equal(before, bucket._contiguous_grads)


@mock_reducer_env(0, 2)
def test_async_explicit_accumulation_supersedes_schedule_and_skip(monkeypatch):
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', True)
    monkeypatch.setattr(RuntimeFlag, 'skip_zero_grad', False)
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    reducer, bucket, x, y = _bucket(1, segments=2)
    reducer.set_async_grad_expected_counts({x: 1, y: 1})
    launch = Mock()
    monkeypatch.setattr(bucket, '_launch_async_reduce', launch)
    for epoch, steps in enumerate((2, 1), 1):
        reducer.grad_accumulation_steps = steps
        for _ in range(steps):
            x.sum().backward()
            y.sum().backward()
            assert launch.call_count == epoch - 1
            x.sum().backward()
        assert launch.call_count == epoch
        reducer.zero_grad()
        assert bucket._seen_grad_counts == {}


@mock_reducer_env(0, 2)
def test_synchronous_reducer_keeps_no_contribution_counts(monkeypatch):
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', False)
    _, bucket, x, _ = _bucket(0, asynchronous=False)
    for _ in range(3):
        x.sum().backward()
    assert not bucket._seen_grad_counts
    assert bucket._contiguous_grads[bucket._pofset[x]].item() == 3


@mock_reducer_env(0, 2)
def test_schedule_validation_preserves_pending_counts(monkeypatch):
    monkeypatch.setattr(RuntimeFlag, 'skip_reducer', False)
    reducer, bucket, x, y = _bucket(0)
    reducer.set_async_grad_expected_counts({x: 2})
    with pytest.raises(ValueError, match='positive integers'):
        reducer.set_async_grad_expected_counts({x: 0})
    x.sum().backward()
    with pytest.raises(RuntimeError, match='reduction is pending'):
        reducer.set_async_grad_expected_counts({x: 1})
    assert bucket._scheduled_grad_counts == {x: 2, y: 1}
    assert bucket._seen_grad_counts == {x: 1}
