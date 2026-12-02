import pytest
import torch
from nnscaler import BackwardValue


def test_backward_priority_preserves_input_graph_boundaries_and_math():
    from nnscaler.runtime.backward import backward_boundaries, prioritize_backward

    x = torch.randn(8, requires_grad=True)
    rx = x.detach().clone().requires_grad_()
    common = x.sin()
    metadata = {'nested': [common]}
    metadata['cycle'] = metadata
    boundaries = backward_boundaries(metadata)
    selected, other = common.tanh().square(), common.cos()
    input_sequence = common.grad_fn._sequence_nr()
    other_sequence = other.grad_fn._sequence_nr()
    leaf = common.grad_fn.next_functions[0][0]
    leaf_sequence = leaf._sequence_nr()
    prioritize_backward((selected,), boundaries)
    priority = selected.grad_fn._sequence_nr()
    prioritize_backward((selected,), boundaries)
    assert selected.grad_fn._sequence_nr() == priority > other_sequence
    assert common.grad_fn._sequence_nr() == input_sequence
    assert other.grad_fn._sequence_nr() == other_sequence
    assert leaf._sequence_nr() == leaf_sequence
    (selected + other).sum().backward()
    (rx.sin().tanh().square() + rx.sin().cos()).sum().backward()
    torch.testing.assert_close(x.grad, rx.grad)


def test_backward_priority_rejects_opaque_input_graphs():
    from types import SimpleNamespace
    from nnscaler.runtime.backward import backward_boundaries

    with pytest.raises(TypeError, match='graph boundaries'):
        backward_boundaries(SimpleNamespace(value=torch.ones(1, requires_grad=True)))


def test_nested_backward_regions_share_one_input_event(monkeypatch):
    from nnscaler.runtime.backward import BackwardLaunchPoint, capture_async_backward

    events = []

    class SourceStream:
        def record_event(self):
            event = object()
            events.append(event)
            return event

    source = SourceStream()
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: source)
    outer, inner = BackwardLaunchPoint(()), BackwardLaunchPoint(())
    with outer, inner:
        captured = capture_async_backward()
    assert outer.captured and inner.captured
    captured.record_ready()
    assert outer.ready_stream is inner.ready_stream is source
    assert outer.ready is inner.ready is events[0]
    captured.record_ready()
    assert outer.ready is inner.ready is events[1]
    assert capture_async_backward() is None


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
@pytest.mark.parametrize('select', ['both', 'one', 'shared', 'error'])
def test_caller_backward_joins_multiple_inputs_before_accumulation(select, device):
    from nnscaler.runtime.backward import (
        CallerBackwardWindow, apply_async_backward, backward_boundaries,
        capture_async_backward, finish_async_backward, prioritize_backward,
    )

    calls = []
    communication = torch.cuda.Stream() if device == 'cuda' else None

    class Transport(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            ctx.point = capture_async_backward()
            return a + 2 * b

        @staticmethod
        def backward(ctx, grad):
            a, b = torch.zeros_like(grad), torch.zeros_like(grad)
            calls.append('submit')
            if communication is not None:
                communication.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(communication):
                    grad.record_stream(communication)
                    torch.cuda._sleep(2_000_000)
                    a.copy_(grad)
                    b.copy_(2 * grad)
                    done = communication.record_event()

            def wait():
                calls.append('wait')
                if communication is not None:
                    torch.cuda.current_stream().wait_event(done)
                else:
                    a.copy_(grad)
                    b.copy_(2 * grad)

            return finish_async_backward(ctx.point, wait, (a, b))

    x, y = [torch.randn(5, device=device, requires_grad=True) for _ in range(2)]
    independent = y.sin()
    def observe(grad):
        calls.append('shared')
        if select == 'error':
            raise RuntimeError('shared backward failed')
    independent.register_hook(observe)
    prioritize_backward((independent,), backward_boundaries((y,)))
    with CallerBackwardWindow((independent,)) as window:
        # Both asynchronous slots contribute to x, along with an ordinary
        # consumer. No partial tensor may reach autograd's addition.
        output = apply_async_backward(Transport, x, x) + x + independent
    if select == 'error':
        with pytest.raises(RuntimeError, match='shared backward failed'):
            output.sum().backward()
        assert calls == ['submit', 'shared', 'wait']
        assert not window.pending
        return
    inputs = {'both': (x, y), 'one': (x,), 'shared': (y,)}[select]
    for _ in range(2):
        calls.clear()
        grads = torch.autograd.grad(output.sum(), inputs, retain_graph=True)
        for value, grad in zip(inputs, grads):
            torch.testing.assert_close(grad, torch.full_like(x, 4) if value is x else y.cos())
        assert calls == (['submit', 'wait'] if select == 'one' else ['submit', 'shared', 'wait'])
        assert not window.pending


def test_backward_submit_exception_still_joins_transport():
    from nnscaler.runtime.backward import BackwardLaunchPoint, finish_async_backward

    class Failed(BackwardLaunchPoint):
        def submitted(self):
            raise RuntimeError('failed independent computation')

    calls = []
    with pytest.raises(RuntimeError, match='failed independent computation'):
        finish_async_backward(Failed(()), lambda: calls.append('wait'), ())
    assert calls == ['wait']


class _Front(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packet):
        ctx.packet = packet
        return x * 2

    @staticmethod
    def backward(ctx, gradient):
        (value,) = ctx.packet.pop()
        return value * 2, None


class _Tail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packet, producer=None, storage=None):
        ctx.packet, ctx.producer, ctx.storage = packet, producer, storage
        return x * 3

    @staticmethod
    def backward(ctx, gradient):
        value = gradient * 3
        if ctx.producer is None:
            ctx.packet.put((value,))
        else:
            caller = torch.cuda.current_stream()
            ctx.producer.wait_stream(caller)
            with torch.cuda.stream(ctx.producer):
                torch.cuda._sleep(20_000_000)
                ctx.storage.copy_(value)
                ctx.packet.put((ctx.storage,))
        return value, None, None, None


def test_backward_values_support_retained_and_pruned_consumers():
    x = torch.randn(16, requires_grad=True)
    packet = BackwardValue(x.device)
    middle = _Front.apply(x, packet)
    y = _Tail.apply(middle, packet, None, None)
    for _ in range(2):
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x, retain_graph=True)[0], torch.full_like(x, 6))
        assert not packet.pending
    torch.testing.assert_close(torch.autograd.grad(y.sum(), middle)[0], torch.full_like(x, 3))
    assert not packet.pending


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_backward_value_waits_for_an_independent_producer():
    producer = torch.cuda.Stream()
    x = torch.ones(128, device='cuda', requires_grad=True)
    storage = torch.zeros_like(x)
    # Warm allocator caches before the delayed producer so allocation cannot
    # accidentally synchronize away the readiness race.
    for _ in range(2):
        packet = BackwardValue(x.device)
        y = _Tail.apply(_Front.apply(x, packet), packet, producer, storage)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.full_like(x, 6))
        torch.cuda.synchronize()
        storage.zero_()
        assert not packet.pending
