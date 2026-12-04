from concurrent.futures import ThreadPoolExecutor

import pytest
import torch


def test_fresh_thread_raises_only_the_node_tied_with_the_wait():
    from nnscaler.runtime.backward import backward_boundaries, prioritize_backward

    def run():
        leaf = torch.ones(1, requires_grad=True)
        first = leaf.sin()
        second = first.square()
        original_second = second.grad_fn._sequence_nr()
        assert first.grad_fn._sequence_nr() == 0 < original_second
        prioritize_backward((second,), backward_boundaries((leaf,)))
        assert first.grad_fn._sequence_nr() == 1
        assert second.grad_fn._sequence_nr() == original_second

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run).result()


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
    selected_sequence = selected.grad_fn._sequence_nr()
    leaf = common.grad_fn.next_functions[0][0]
    leaf_sequence = leaf._sequence_nr()
    prioritize_backward((selected,), boundaries)
    assert selected.grad_fn._sequence_nr() == selected_sequence
    prioritize_backward((selected,), boundaries)
    assert selected.grad_fn._sequence_nr() == selected_sequence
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


def test_synchronous_fallback_rejects_an_active_backward_window():
    from nnscaler.runtime.backward import BackwardLaunchPoint, require_async_backend

    require_async_backend('example')
    with BackwardLaunchPoint(()):
        with pytest.raises(RuntimeError, match='requires the example asynchronous backend'):
            require_async_backend('example')
    require_async_backend('example')
