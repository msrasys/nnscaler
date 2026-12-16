# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import pytest
import torch

from nnscaler.flags import RuntimeFlag
from nnscaler.runtime.adapter.reducer import Reducer, accumulate_reducer_grad, mark_reducer_grad_ready
from tests.utils import mock_reducer_env


@pytest.mark.parametrize('uniform', [False, True])
@pytest.mark.parametrize('zero', [0, 1])
@mock_reducer_env(0, 2)
def test_excess_parameter_gradient_rejected_before_buffer_write(uniform, zero):
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    reducer = Reducer([0, 1], async_op=True, zero=zero)
    reducer.add_param(first)
    reducer.add_param(second)
    reducer.build_buckets()
    bucket = reducer.buckets[0]
    bucket._launch_async_reduce = Mock()
    if uniform:
        reducer.grad_accumulation_steps = 2
        expected = 2
    else:
        reducer.set_async_grad_expected_counts({first: 1, second: 2})
        expected = 1
    with patch.object(RuntimeFlag, 'skip_reducer', False):
        for _ in range(expected):
            first.sum().backward()
        before = bucket._contiguous_grads.clone()
        count = bucket._async_param_cnt
        seen = dict(bucket._async_seen_param_cnt)
        with pytest.raises(RuntimeError, match='more async reducer gradient contributions'):
            first.sum().backward()
    torch.testing.assert_close(bucket._contiguous_grads, before, rtol=0, atol=0)
    assert bucket._async_param_cnt == count
    assert bucket._async_seen_param_cnt == seen
    bucket._launch_async_reduce.assert_not_called()


@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('skip_reducer', [False, True])
@mock_reducer_env(0, 2)
def test_inflight_reduction_buffer_cannot_be_modified(manual, skip_reducer):
    param = torch.nn.Parameter(torch.zeros(2))
    reducer = Reducer([0, 1], async_op=True)
    reducer.add_param(param)
    reducer.build_buckets()
    bucket = reducer.buckets[0]

    def launch():
        bucket._async_handle = Mock()

    bucket._launch_async_reduce = Mock(side_effect=launch)
    with patch.object(RuntimeFlag, 'skip_reducer', False):
        param.sum().backward()
    before = bucket._contiguous_grads.clone()
    with patch.object(RuntimeFlag, 'skip_reducer', skip_reducer):
        with pytest.raises(RuntimeError, match='more async reducer gradient contributions'):
            if manual:
                accumulate_reducer_grad(param, torch.ones(2))
            else:
                param.sum().backward()
    torch.testing.assert_close(bucket._contiguous_grads, before, rtol=0, atol=0)
    bucket._launch_async_reduce.assert_called_once_with()


@mock_reducer_env(0, 2)
def test_manual_slice_rejected_before_excess_write():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    reducer = Reducer([0, 1], async_op=True)
    reducer.add_param(first)
    reducer.add_param(second)
    reducer.build_buckets()
    bucket = reducer.buckets[0]
    with patch.object(RuntimeFlag, 'skip_reducer', False):
        first.sum().backward()
        before = bucket._contiguous_grads.clone()
        with pytest.raises(RuntimeError, match='more async reducer gradient contributions'):
            accumulate_reducer_grad(first, torch.ones(1), offset=1)
    torch.testing.assert_close(bucket._contiguous_grads, before, rtol=0, atol=0)


@mock_reducer_env(0, 1)
@pytest.mark.parametrize('asynchronous', [False, True])
def test_native_gradient_cannot_publish_incomplete_manual_slices(asynchronous, monkeypatch):
    parameter = torch.nn.Parameter(torch.zeros(2))
    reducer = Reducer([0], async_op=asynchronous)
    reducer.add_param(parameter)
    reducer.build_buckets()
    bucket = reducer.buckets[0]
    all_reduce = Mock()
    monkeypatch.setattr(torch.distributed, 'all_reduce', all_reduce)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

    assert accumulate_reducer_grad(parameter, torch.tensor([3.0]), offset=1)
    before = bucket._contiguous_grads.clone()
    with pytest.raises(RuntimeError, match='incomplete manual gradient'):
        parameter.sum().backward()
    torch.testing.assert_close(bucket._contiguous_grads, before, rtol=0, atol=0)
    assert bucket._async_param_cnt == 0
    with pytest.raises(RuntimeError):
        reducer.sync_grads()
    all_reduce.assert_not_called()

    reducer.zero_grad()
    assert accumulate_reducer_grad(parameter, torch.tensor([3.0]), offset=1)
    assert mark_reducer_grad_ready(parameter)
    parameter.sum().backward()
    reducer.sync_grads()
    torch.testing.assert_close(parameter.grad, torch.tensor([1.0, 4.0]), rtol=0, atol=0)
    all_reduce.assert_called_once()


@mock_reducer_env(0, 1)
def test_sync_closes_completed_submissions_and_rejects_late_manual_writes(monkeypatch):
    param = torch.nn.Parameter(torch.zeros(2))
    reducer = Reducer([0])
    reducer.add_param(param)
    reducer.build_buckets()
    bucket = reducer.buckets[0]
    entered, release, contended = Event(), Event(), Event()
    add = bucket._add_gradient
    lock = bucket._gradient_submission_lock

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def paused_add(*args):
        entered.set()
        assert release.wait(5)
        add(*args)

    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(bucket, '_add_gradient', paused_add)
    monkeypatch.setattr(bucket, '_gradient_submission_lock', ObservedLock())
    with ThreadPoolExecutor(2) as pool:
        backward = pool.submit(param.sum().backward)
        try:
            assert entered.wait(5)
            synchronized = pool.submit(reducer.sync_grads)
            assert contended.wait(5)
            assert not synchronized.done()
        finally:
            release.set()
        backward.result(timeout=5)
        synchronized.result(timeout=5)
    torch.testing.assert_close(param.grad, torch.ones_like(param))
    with pytest.raises(RuntimeError, match='submission is closed'):
        accumulate_reducer_grad(param, torch.ones_like(param))
    torch.testing.assert_close(param.grad, torch.ones_like(param))

    reducer.zero_grad()
    assert accumulate_reducer_grad(param, torch.ones_like(param))
    with pytest.raises(RuntimeError, match='incomplete manual gradients'):
        reducer.sync_grads()
    reducer.zero_grad()
    param.sum().backward()
    reducer.sync_grads()
    torch.testing.assert_close(param.grad, torch.ones_like(param))
