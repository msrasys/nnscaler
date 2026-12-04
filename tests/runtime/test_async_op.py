# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler import AsyncTransport, ModuleStreams
from nnscaler.runtime.async_op import AsyncResult, register_async_op
from nnscaler.runtime.stream import AsyncOperators, drain_stream_holds

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def test_transport_binds_replaced_input_and_waits_for_adjoint():
    order = []

    def submit(x, *, scale):
        assert not torch.is_grad_enabled()
        return (scale * x,), 'handle', lambda: order.append('forward')

    def adjoint(handle, delta):
        assert handle == 'handle'
        gradient = torch.empty_like(delta)
        def wait():
            order.append('adjoint')
            gradient.copy_(2 * delta)
        return (gradient,), wait

    transport = AsyncTransport(submit, adjoint)
    def anchor(x, *, scale):
        return transport(x, scale=scale)

    transport.register(anchor)
    original = torch.tensor(3., requires_grad=True)
    rebound = original.detach().requires_grad_()
    with AsyncOperators() as ops:
        pending = ops.submit(anchor, original, scale=2)
        assert not order
        out, = pending.complete(rebound, scale=2)
    out.backward(retain_graph=True)
    out.backward()
    assert order == ['forward', 'adjoint', 'adjoint']
    assert original.grad is None and rebound.grad.item() == 4.
    assert out.grad_fn.state is None


@pytest.mark.parametrize('invalid_forward', [True, False])
def test_transport_drains_invalid_payload_or_gradient_arity(invalid_forward):
    order = []
    def submit(x):
        return (x if invalid_forward else (x,)), None, lambda: order.append('forward')

    transport = AsyncTransport(submit, lambda state, dy: ((), lambda: order.append('adjoint')))
    x = torch.tensor(1., requires_grad=True)
    if invalid_forward:
        with pytest.raises(TypeError, match='outputs must be a tuple'):
            transport(x)
        assert order == ['forward']
    else:
        out, = transport(x)
        with pytest.raises(ValueError, match='one gradient'):
            out.backward()
        assert order == ['forward', 'adjoint']


@pytest.mark.parametrize('missing', ['task', 'priority'])
def test_missing_private_api_is_reported_only_for_scheduled_backward(monkeypatch, missing):
    from nnscaler.runtime.backward import CallerBackwardWindow, _WaitForBackward

    x = torch.tensor(1., requires_grad=True)
    if missing == 'task':
        monkeypatch.setattr(torch._C, '_current_graph_task_id', None)
    else:
        gate, = _WaitForBackward.apply(None, x)
        monkeypatch.setattr(type(gate.grad_fn), '_set_sequence_nr', None)
    transport = AsyncTransport(lambda x: ((x.clone(),), None, None), lambda state, dy: ((dy,), None))
    out, = transport(x)
    out.backward()
    assert x.grad.item() == 1.
    with CallerBackwardWindow((x.sin(),)), pytest.raises(RuntimeError, match='backward_on requires PyTorch autograd'):
        transport(x)


class PreparedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output):
        ctx.save_for_backward(x)
        return output

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad * 2 * x, None


@pytest.mark.parametrize('fail', [False, True])
@pytest.mark.parametrize('managed', [False, True])
@requires_cuda
def test_async_submission_precedes_side_compute_and_closes_on_error(fail, managed):
    x = torch.randn(1 << 16, device='cuda', requires_grad=True)
    expected = x.detach().clone().requires_grad_()
    done, side_done = torch.cuda.Event(), torch.cuda.Event()
    communication = torch.cuda.Stream()
    waited = []

    def operation(value):
        return value.square()

    def submit(value):
        caller = torch.cuda.current_stream()
        communication.wait_stream(caller)
        with torch.cuda.stream(communication), torch.no_grad():
            output = torch.empty_like(value)
            torch.cuda._sleep(500_000_000)
            torch.square(value, out=output)
            done.record()
        value.record_stream(communication)
        if managed:
            output.record_stream(caller)

        def wait():
            waited.append(True)
            torch.cuda.current_stream().wait_event(done)

        return AsyncResult(output, wait, manages_lifetime=managed)

    register_async_op(operation, submit=submit, complete=lambda value, original: PreparedSquare.apply(original, value))
    # Cold allocation or CUDA lazy module loading can synchronize away overlap.
    with torch.cuda.stream(communication), torch.no_grad():
        warm_output = torch.empty_like(x)
        torch.square(x, out=warm_output)
        done.record()
    with ModuleStreams() as streams:
        with streams.fork('warm', 'async_op_test', (x,)):
            warm = x.sin()
        streams.publish((warm,))
    del warm, warm_output
    torch.cuda.synchronize()
    try:
        with ModuleStreams() as streams:
            streams.capture('side')
            pending = streams.submit(operation, x)
            with streams.fork('side', 'async_op_test', (x,)):
                side = x.sin()
                side_done.record()
            streams.publish((side,))
            side_done.synchronize()
            assert not done.query(), 'Side computation ran after communication completion'
            if fail:
                raise ValueError('side branch failed')
            result = pending.complete(x)
            streams.join('side')
            result = result + side
    except ValueError as error:
        assert fail and str(error) == 'side branch failed'
    assert waited == [True]
    if not fail:
        reference = expected.square() + expected.sin()
        result.sum().backward()
        reference.sum().backward()
        torch.testing.assert_close(result, reference)
        torch.testing.assert_close(x.grad, expected.grad)
    torch.cuda.synchronize()
    drain_stream_holds(wait=True)


@pytest.mark.parametrize('managed', [False, True])
@requires_cuda
def test_async_storage_survives_foreign_stream_reuse(managed):
    producer, caller, private = (torch.cuda.Stream() for _ in range(3))
    size = 1 << 20
    for stream in (producer, caller, private):
        with torch.cuda.stream(stream):
            warm = [torch.empty(size, device='cuda').fill_(-11) for _ in range(16)]
            cloned = warm[0].clone()
        del warm, cloned
    torch.cuda.synchronize()
    with torch.cuda.stream(producer):
        inputs = [torch.full((size,), 3., device='cuda')]

    def identity(x):
        return x.clone()

    def submit(x):
        private.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(private):
            torch.cuda._sleep(100_000_000)
            output = x.clone()
            done = torch.cuda.Event()
            done.record()
        if managed:
            x.record_stream(private)
            output.record_stream(caller)
        return AsyncResult(output, lambda: caller.wait_event(done), manages_lifetime=managed)

    register_async_op(identity, submit=submit, complete=lambda output, x: output)
    with torch.cuda.stream(caller), ModuleStreams() as streams:
        caller.wait_stream(producer)
        pending = streams.submit(identity, inputs[0])
        output = pending.complete(inputs.pop())
        torch.cuda._sleep(100_000_000)
        result = output + 7
        del output
    for stream in (producer, private):
        with torch.cuda.stream(stream):
            pressure = [torch.empty(size, device='cuda').fill_(-19) for _ in range(16)]
        del pressure
    torch.cuda.synchronize()
    torch.testing.assert_close(result, torch.full_like(result, 10), rtol=0, atol=0)
    drain_stream_holds(wait=True)


@pytest.mark.parametrize('body_error', [False, True])
def test_failed_wait_still_drains_all_siblings(body_error, monkeypatch):
    from nnscaler.runtime.async_op import _operators
    from nnscaler.runtime.stream import AsyncOperators

    waits = []

    def op(name):
        def operation():
            pass

        def wait():
            waits.append(name)
            if name == 'failed':
                raise RuntimeError('failed wait')

        # Make this test's local backend registrations temporary.
        monkeypatch.setitem(_operators, f'{operation.__module__}.{operation.__name__}', (False, 1))
        register_async_op(operation, submit=lambda: AsyncResult(None, wait), complete=lambda _: None)
        return operation

    with pytest.raises(RuntimeError, match='original body failure' if body_error else 'failed wait'):
        with AsyncOperators() as scope:
            first = scope.submit(op('failed'))
            second = scope.submit(op('healthy'))
            if body_error:
                raise RuntimeError('original body failure')
            first.complete()
    assert waits == ['failed', 'healthy']
    assert first._closed and second._closed
    assert not scope.pending_ops


def test_module_exit_drains_other_events_and_streams_on_join_failure(monkeypatch):
    from contextlib import contextmanager
    from nnscaler.runtime import stream

    waits = []

    class Caller:
        def wait_event(self, event):
            waits.append(event)
            if event == 'bad':
                raise RuntimeError('failed event join')

        def wait_stream(self, other):
            waits.append(other)

    @contextmanager
    def guard(owners, enabled):
        assert owners == ['retained owner'] and enabled
        waits.append('release')
        yield ()

    caller = Caller()
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: caller)
    monkeypatch.setattr(stream, 'input_stream_lifetime', guard)
    with pytest.raises(RuntimeError, match='failed event join'):
        with ModuleStreams() as scope:
            scope.events.update(a='bad', b='good')
            scope.streams.add('side stream')
            scope.owners.append('retained owner')
    assert waits == ['bad', 'good', 'side stream', 'release']
    assert scope.owners == []
