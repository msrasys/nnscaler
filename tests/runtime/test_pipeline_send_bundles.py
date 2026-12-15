# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from datetime import timedelta
import gc
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nnscaler.runtime import executor
from nnscaler.runtime.adapter import collectives
from nnscaler.runtime.executor import Executor


class SendWork:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1

    def is_completed(self):
        return True


def test_send_bundle_owns_source_and_retires_fifo():
    handler = executor._AsyncCommHandler()
    order = []
    inputs = [torch.randn(3, requires_grad=True) for _ in range(3)]
    refs = []
    for i, x in enumerate(inputs):
        handler.reserve_send_bundle('edge', 2)
        handler.begin_send_bundle('edge')
        out = x * 2
        refs.append(weakref.ref(out))
        work = SendWork()
        release = executor._defer_release_after_send(out)

        def complete(i=i, work=work, release=release):
            assert work.waits == 1
            order.append(i)
            release()

        handler.hold_send(out, work, complete)
        handler.drain_sends_completed()
        assert order == ([] if i < 2 else [0])
        handler.end_send_bundle()
        del out
        gc.collect()
        assert refs[i]() is not None
    handler.drain()
    assert order == [0, 1, 2]
    assert all(r() is None for r in refs)
    handler.check_clear()


def test_send_completion_after_backward_leaves_source_intact():
    handler = executor._AsyncCommHandler()
    x = torch.randn(4, requires_grad=True)
    out = Executor.fexecute('sent', lambda t: 3 * t, x)
    expected = out.detach().clone()
    handler.begin_send_bundle('edge')
    handler.hold_send(out, SendWork(), executor._defer_release_after_send(out))
    handler.end_send_bundle()
    grad = Executor.backward('sent', [x], [out], [torch.ones_like(x)])
    handler.drain_sends()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(grad, torch.full_like(x, 3), rtol=0, atol=0)
    handler.check_clear()


def test_bundle_input_waits_and_deferred_receive_callbacks():
    handler = executor._AsyncCommHandler()
    with patch.object(executor, '_instance', handler):
        plain = torch.zeros(3)
        old = SendWork()
        handler.hold_send(plain, old)
        recv = SendWork()
        consumer = torch.zeros(3)
        handler.submit(consumer, [recv], lambda t: t.fill_(7))
        handler.begin_send_bundle('edge')
        result = Executor.aexecute(lambda t: t.sum(), consumer, requires_grad=False)
        assert result.item() == 21 and recv.waits == 1 and old.waits == 0
        with pytest.raises(RuntimeError, match='send bundle is active'):
            handler.drain_sends()
        handler.end_send_bundle()
        plain_work, assembly_work = SendWork(), SendWork()
        pending = torch.zeros(3)
        handler.submit(plain, [plain_work])
        handler.submit(pending, [assembly_work], lambda t: t.fill_(9))
        handler.drain()
        assert old.waits == plain_work.waits == 1 and assembly_work.waits == 0
        assert handler.wait(pending).tolist() == [9, 9, 9]
        handler.check_clear()


def _send_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.new_group([0, 1], backend='gloo')
        get_group = SimpleNamespace(get_p2p_group=lambda src, dst: group)
        with patch.object(collectives, 'DeviceGroup', return_value=get_group), \
             patch.object(torch.cuda, 'current_device', return_value='cpu'):
            x = torch.arange(24, dtype=torch.float32).reshape(4, 6).requires_grad_()
            expected = 3 * x.detach()
            handler = executor.AsyncCommHandler()
            if rank == 0:
                out = Executor.fexecute('sent', lambda a: a * 3, x)
                for transpose in (True, False):
                    handler.begin_send_bundle('edge')
                    # First transfer owns a separate contiguous copy. Both are
                    # holding this same boundary output for delayed release.
                    buf = out.T if transpose else out
                    collectives.move(buf, buf.shape, buf.dtype, 0, 1, async_op=True, release_after_send=out)
                    handler.end_send_bundle()
                    del buf
                handler.reserve_send_bundle('edge', 2)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                handler.reserve_send_bundle('edge', 1)
                if executor._release_storage_enabled:
                    assert out.untyped_storage().nbytes() == out.element_size()
                grad = Executor.backward('sent', [x], [out], [torch.ones_like(x)])
                torch.testing.assert_close(grad, torch.full_like(x, 3), rtol=0, atol=0)
            else:
                for value in (expected.T, expected):
                    recv = collectives.move(None, value.shape, value.dtype, 0, 1, async_op=True)
                    torch.testing.assert_close(handler.wait(recv), value, rtol=0, atol=0)

            # A synchronous send may finish while an earlier asynchronous
            # send still holds the root. Wait for both before releasing it.
            if rank == 0:
                out = Executor.fexecute('mixed', lambda a: a * 3, x)
                collectives.move(out, out.shape, out.dtype, 0, 1, async_op=True, release_after_send=out)
                result = collectives.move(out, out.shape, out.dtype, 0, 1, release_after_send=out)
                assert result is out
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                del result
                handler.drain_sends()
                if executor._release_storage_enabled:
                    assert out.untyped_storage().nbytes() == out.element_size()
                grad = Executor.backward('mixed', [x], [out], [torch.ones_like(x)])
                torch.testing.assert_close(grad, torch.full_like(x, 3), rtol=0, atol=0)
            else:
                for _ in range(2):
                    recv = collectives.move(None, expected.shape, expected.dtype, 0, 1)
                    torch.testing.assert_close(recv, expected, rtol=0, atol=0)
            handler.drain()
            handler.check_clear()
            Executor.check_clear()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo unavailable')
def test_generated_move_send_bundles_gloo(tmp_path):
    # Earlier tests may already have initialized the autograd thread pool.
    mp.start_processes(_send_worker, args=((tmp_path / 'rendezvous').as_uri(),), nprocs=2,
                       start_method='spawn', join=True)


@pytest.mark.skipif(not executor._release_storage_enabled, reason='Storage release unavailable')
def test_native_async_move_keeps_backend_reference_off_backward_root(monkeypatch):
    # Like a backend Work object, retain exactly the tensor passed to isend.
    handler = executor._AsyncCommHandler()
    monkeypatch.setattr(executor, '_instance', handler)
    monkeypatch.setattr(collectives, 'DeviceGroup', lambda: SimpleNamespace(get_p2p_group=lambda src, dst: None))
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    work = SendWork()

    def isend(tensor, dst, group):
        work.sent = tensor
        return work

    monkeypatch.setattr(dist, 'isend', isend)
    x = torch.arange(24, dtype=torch.float32, requires_grad=True)
    output = Executor.fexecute('async_output', lambda t: 3 * t, x)
    ptr = output.data_ptr()
    collectives.move(output, output.shape, output.dtype, 0, 1, async_op=True)
    Executor.release_storage(output)
    assert getattr(output, executor._RELEASED_TAG, False)
    assert work.sent.data_ptr() == ptr
    torch.testing.assert_close(work.sent, 3 * x.detach(), rtol=0, atol=0)
    handler.drain_sends()
    gradient = Executor.backward('async_output', [x], [output], [torch.ones_like(x)])
    torch.testing.assert_close(gradient, torch.full_like(x, 3), rtol=0, atol=0)
    handler.check_clear()
    Executor.check_clear()


def test_deployed_executor_explicit_stream_tracking():
    x = torch.tensor([3.0], requires_grad=True)
    y = executor.fexecute('segment', torch.square, x, track_stream=False)
    dx = executor.backward('segment', [x], [y], [torch.ones_like(y)], track_stream=False)
    torch.testing.assert_close(dx, torch.tensor([6.0]))
    result = executor.aexecute(torch.square, x, requires_grad=False, track_stream=False)
    assert result.item() == 9.0 and not result.requires_grad

    for fn, args in [(executor.fexecute, ('unused', torch.square, x)),
                     (executor.aexecute, (torch.square, x)),
                     (executor.backward, ('unused', [x], [y], [torch.ones_like(y)]))]:
        with pytest.raises(NotImplementedError, match='stream lifetime tracking'):
            fn(*args, track_stream=True)
    assert 'unused' not in Executor._detach


@pytest.mark.skipif(not executor._release_storage_enabled, reason='Storage release unavailable')
@pytest.mark.parametrize('async_op', [False, True])
@pytest.mark.parametrize('holder', ['sole', 'python', 'autograd', 'separate_buffer'])
def test_move_releases_only_unshared_backward_root(monkeypatch, holder, async_op):
    handler = executor._AsyncCommHandler()
    monkeypatch.setattr(executor, '_instance', handler)
    monkeypatch.setattr(collectives, 'DeviceGroup', lambda: SimpleNamespace(get_p2p_group=lambda src, dst: None))
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    x = torch.arange(24, dtype=torch.float32, requires_grad=True)
    output = Executor.fexecute('sent_output', lambda t: 3 * t, x)
    other = output if holder == 'python' else None
    saved = output.square() if holder == 'autograd' else None
    expected = 3 * x.detach()

    def send(tensor, dst, group):
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        return SendWork()

    monkeypatch.setattr(dist, 'isend' if async_op else 'send', send)
    if holder == 'separate_buffer':
        buffer = output.detach().clone()
        result = collectives.move(buffer, buffer.shape, buffer.dtype, 0, 1, async_op=async_op, release_after_send=output)
        assert result is buffer
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    else:
        result = collectives.move(output, output.shape, output.dtype, 0, 1, async_op=async_op, release_after_send=output)
        assert result is output
    del result
    if async_op:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        handler.drain_sends()
    handler.check_clear()
    gradient = Executor.backward('sent_output', [x], [output], [torch.ones_like(x)])
    if other is not None or saved is not None:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    else:
        assert getattr(output, executor._RELEASED_TAG, False)
        assert output.untyped_storage().nbytes() == output.element_size()
    torch.testing.assert_close(gradient, torch.full_like(x, 3), rtol=0, atol=0)
    Executor.check_clear()
