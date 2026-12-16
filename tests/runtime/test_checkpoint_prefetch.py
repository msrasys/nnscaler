import gc
import weakref
from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint, CheckpointError

import nnscaler
from nnscaler.runtime.backward import capture_async_backward
from nnscaler.runtime.checkpoint_prefetch import Budget, Prefetch


@pytest.mark.parametrize('when', ['forward', 'backward'])
def test_prefetched_values_preserve_math_and_repeat_backward(when):
    torch.manual_seed(19)
    x = torch.randn(8, 8, requires_grad=True)
    weight = torch.randn(8, 8, requires_grad=True)
    rx, rw = x.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_()
    calls = []
    budget = Budget(1 << 20)
    point = Prefetch('default', budget)

    def function(value):
        calls.append(True)
        return ((value @ weight).sin() @ weight.t()).cos()

    class Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.point = capture_async_backward()
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.point.record_ready()
            ctx.point.submitted()
            return grad

    y = checkpoint(function, x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x, weight)))
    expected = ((rx @ rw).sin() @ rw.t()).cos()
    if when == 'forward':
        assert point.prefetch()
        point.finish_forward()
        assert len(calls) == 2
        output = y
    else:
        with point:
            output = Anchor.apply(y)
    for iteration in range(2):
        output.sum().backward(retain_graph=iteration == 0)
        expected.sum().backward(retain_graph=iteration == 0)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, rx.grad, rtol=0, atol=0)
        torch.testing.assert_close(weight.grad, rw.grad, rtol=0, atol=0)
        assert budget.used == 0
        assert len(calls) == iteration + 2
        x.grad = weight.grad = rx.grad = rw.grad = None


def test_budget_falls_back_to_normal_recompute():
    point = Prefetch('default', Budget(0))
    x = torch.randn(4, requires_grad=True)
    calls = []
    def f(x):
        calls.append(True)
        return x.sin().square()
    y = checkpoint(f, x, use_reentrant=False, context_fn=lambda: point.contexts((x,)))
    assert not point.prefetch()
    assert len(calls) == 1
    y.sum().backward()
    assert len(calls) == 2
    assert point.budget.used == 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
@pytest.mark.parametrize('limit,expected_prefetch', [(1, False), (1024, True)])
def test_saved_input_hooks_restore_only_when_replay_is_admitted(limit, expected_prefetch, device):
    from torch.multiprocessing.reductions import StorageWeakRef

    x = torch.linspace(-1, 1, 16, device=device, requires_grad=True)
    activation = x * 2
    original = StorageWeakRef(activation.untyped_storage())
    point = Prefetch('default', Budget(limit))
    restored = []

    def pack(value):
        return value.device, value.detach().to('cpu', copy=True)

    def unpack(stored):
        target, cpu = stored
        value = cpu.to(target, copy=True)
        if value.numel():
            restored.append(weakref.ref(value))
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y = checkpoint(lambda v: v.sin().square(), activation, use_reentrant=False,
                       context_fn=lambda: point.contexts((activation,)))
    del activation
    assert original.expired()
    assert restored == []
    assert point.prefetch() == expected_prefetch
    assert len(restored) == int(expected_prefetch)
    y.sum().backward()
    torch.testing.assert_close(x.grad, 4 * (2 * x).sin() * (2 * x).cos())
    assert len(restored) == 1 and restored[0]() is None
    point.budget.poll(wait=True)
    assert point.budget.used == 0


@pytest.mark.parametrize('padding,admitted', [(0, True), (256, False)])
def test_saved_input_hooks_can_restore_aliases_in_new_storage(padding, admitted):
    x = torch.linspace(0, 1, 16, requires_grad=True)
    view = x.view_as(x)
    point = Prefetch('default', Budget(256))

    def restore(tensor):
        restored = torch.empty(tensor.numel() + padding)[:tensor.numel()].view_as(tensor)
        return restored.copy_(tensor)

    with torch.autograd.graph.saved_tensors_hooks(lambda v: v.detach().clone(), restore):
        out = checkpoint(lambda a, b: a.sin() * b.cos(), x, view, use_reentrant=False,
                         context_fn=lambda: point.contexts((x, view)))
    assert point.prefetch() == admitted
    assert point.budget.used == (256 if admitted else 0)
    out.sum().backward()
    torch.testing.assert_close(x.grad, (2 * x).cos())
    assert point.budget.used == 0


def test_device_budget_limit_is_local_and_reservations_are_shared():
    def model(limit):
        v = torch.linspace(0, 1, 16, requires_grad=True)
        p = Prefetch('default', limit)
        out = checkpoint(lambda t: t.sin().square(), v, use_reentrant=False,
                         context_fn=lambda: p.contexts((v,)))
        return p, out

    tiny, tiny_out = model(4)
    other, other_out = model(1024)
    one_layer, one_layer_out = model(64)
    assert not tiny.prefetch()  # A later policy cannot raise this point's 4-byte limit.
    assert other.prefetch()
    assert not one_layer.prefetch()  # The same device already has 64 bytes in flight.
    other_out.sum().backward()
    assert one_layer.prefetch()
    one_layer_out.sum().backward()
    tiny_out.sum().backward()
    assert tiny.budget.used == one_layer.budget.used == other.budget.used == 0


def test_failed_backward_releases_reservation_and_retained_graph_can_retry():
    class FailOnce(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.point = capture_async_backward()
            ctx.fail = True
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.point.record_ready()
            ctx.point.submitted()
            if ctx.fail:
                ctx.fail = False
                raise RuntimeError('failed after checkpoint prefetch')
            return grad

    x = torch.linspace(0, 1, 16, requires_grad=True)
    activation = 2 * x
    original = weakref.ref(activation)
    point = Prefetch('default', Budget(1024))
    y = checkpoint(lambda t: t.sin().square(), activation, use_reentrant=False,
                   context_fn=lambda: point.contexts((activation,)))
    with point:
        output = FailOnce.apply(y)
    del activation, y
    with pytest.raises(RuntimeError, match='failed after checkpoint prefetch'):
        output.sum().backward(retain_graph=True)
    assert not point.gids and point.budget.used == 0
    output.sum().backward()
    torch.testing.assert_close(x.grad, 4 * (2 * x).sin() * (2 * x).cos())
    assert original() is None and point.budget.used == 0


def test_caller_backward_reuses_one_layer_budget_in_a_single_graph_task():
    class Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.point = capture_async_backward()
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.point.record_ready()
            ctx.point.submitted()
            return grad

    x = torch.linspace(-1, 1, 8, requires_grad=True)
    budget = Budget(x.numel() * x.element_size())
    points = [Prefetch('default', budget) for _ in range(3)]
    value = expected = x
    def transform(v):
        return v.sin().square()

    for point in points:
        value = checkpoint(transform, value, use_reentrant=False,
                           context_fn=lambda p=point, v=value: p.contexts((v,)))
        with point:
            value = Anchor.apply(value)
        expected = transform(expected)
    dx, = torch.autograd.grad(value.sum(), x)
    reference, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(dx, reference)
    assert budget.peak == budget.limit and budget.used == 0
    for point in points:
        assert point.stats['estimated_bytes'] == point.stats['retained_bytes'] == budget.limit
        assert point.stats['launched'] == point.stats['reused'] == point.stats['consumer_releases'] == 1
        assert point.stats['budget_skips'] == 0


def test_pruned_backward_cache_does_not_count_as_reused():
    class Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, independent):
            ctx.point = capture_async_backward()
            return value + independent

        @staticmethod
        def backward(ctx, grad):
            ctx.point.record_ready()
            ctx.point.submitted()
            return grad, grad

    x = torch.linspace(-1, 1, 8, requires_grad=True)
    independent = torch.ones_like(x, requires_grad=True)
    point = Prefetch('default', Budget(1024))
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False, context_fn=lambda: point.contexts((x,)))
    with point:
        z = Anchor.apply(y, independent)
    observed, = torch.autograd.grad(z.sum(), independent)
    torch.testing.assert_close(observed, torch.ones_like(independent))
    assert point.stats['launched'] == 1 and point.stats['reused'] == point.stats['consumer_releases'] == 0
    assert point.budget.used == 0


def test_prefetch_restores_rng_and_releases_abandoned_graph():
    torch.manual_seed(71)
    x = torch.randn(16, requires_grad=True)
    budget = Budget(1 << 20)
    point = Prefetch('default', budget)
    y = checkpoint(lambda v: (v * torch.rand_like(v)).sin(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    rng = torch.get_rng_state()
    assert point.prefetch()
    assert torch.equal(torch.get_rng_state(), rng)
    assert budget.used
    del y, point
    gc.collect()
    assert budget.used == 0


def test_metadata_failure_releases_reservation():
    point = Prefetch('default', Budget(1 << 20))
    x = torch.randn(4, requires_grad=True)
    calls = []
    def f(x):
        calls.append(True)
        return x.sin() if len(calls) == 1 else x[:2].sin()
    y = checkpoint(f, x, use_reentrant=False, context_fn=lambda: point.contexts((x,)))
    with pytest.raises(CheckpointError):
        point.prefetch()
    assert point.budget.used == 0


def test_input_version_failure_releases_reservation():
    point = Prefetch('default', Budget(1 << 20))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        point.prefetch()
    assert point.budget.used == 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
@pytest.mark.parametrize('modified', [None, 'key', 'value', 'attribute'])
def test_prefetch_tracks_ordered_dict_inputs(device, modified):
    leaves = {name: torch.tensor(1., device=device, requires_grad=True)
              for name in ('key', 'value', 'attribute')}
    inputs = OrderedDict([(leaves['key'], leaves['value'])])
    inputs.extra = leaves['attribute']
    point = Prefetch('default', Budget(1024))

    def function(mapping):
        key, value = next(iter(mapping.items()))
        return (key + value + mapping.extra).sin()

    y = checkpoint(function, inputs, use_reentrant=False, context_fn=lambda: point.contexts((inputs,)))
    assert point.device == leaves['key'].device
    assert point.prefetch()
    if modified is None:
        y.backward()
        for value in leaves.values():
            torch.testing.assert_close(value.grad, value.new_tensor(3.).cos())
    else:
        with torch.no_grad():
            leaves[modified].add_(1.)
        with pytest.raises(RuntimeError, match='modified by an inplace operation'):
            y.backward()
    point.budget.poll(wait=True)
    assert point.budget.used == 0


def test_prefetch_rejects_uninspectable_mapping_before_forward():
    class CustomMap(OrderedDict):
        def values(self):
            raise AssertionError('prefetch must not invoke a custom iterator')

    inputs = CustomMap(x=torch.ones((), requires_grad=True))
    point = Prefetch('default', Budget(1024))
    with pytest.raises(TypeError, match='Checkpoint prefetch cannot inspect CustomMap'):
        checkpoint(lambda m: m['x'].sin(), inputs, use_reentrant=False,
                   context_fn=lambda: point.contexts((inputs,)))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_prefetch_allows_opaque_transport_metadata(device):
    class Handle:
        def __init__(self):
            self.stream = None

        def __iter__(self):
            raise AssertionError('prefetch must not consume a transport handle')

        def record_stream(self, stream):
            self.stream = stream

    point = Prefetch('default', Budget(1024))
    x = torch.tensor(1., device=device, requires_grad=True)
    handle, counts = Handle(), np.array([2])
    args = (x, handle, counts)

    def function(value, metadata, counts):
        assert metadata is handle
        return (value * int(counts[0])).sin()

    y = checkpoint(function, *args, use_reentrant=False, context_fn=lambda: point.contexts(args))
    assert point.prefetch()
    y.backward()
    torch.testing.assert_close(x.grad, 2 * x.new_tensor(2.).cos())
    if x.is_cuda:
        assert handle.stream == torch.cuda.current_stream()


def test_closed_over_parameter_mutation_after_prefetch_releases_budget():
    point = Prefetch('default', Budget(1 << 20))
    x = torch.randn(4, 4, requires_grad=True)
    weight = torch.randn(4, 4, requires_grad=True)
    y = checkpoint(lambda value: (value @ weight).sin(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x, weight)))
    assert point.prefetch()
    with torch.no_grad():
        weight.add_(1)
    with pytest.raises(RuntimeError, match='inplace'):
        y.sum().backward()
    assert point.budget.used == 0


@pytest.mark.parametrize('when', ['forward', 'backward'])
def test_input_mutation_after_prefetch_still_rejects_stale_values(when):
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    class MutatingAnchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.point = capture_async_backward()
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.point.record_ready()
            ctx.point.submitted()
            with torch.no_grad():
                x.add_(1)
            return grad

    if when == 'forward':
        assert point.prefetch()
        with torch.no_grad():
            x.add_(1)
    else:
        with point:
            y = MutatingAnchor.apply(y)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        y.sum().backward()
    assert point.budget.used == 0 and not point.gids


def test_larger_replayed_storage_falls_back_to_on_demand_replay():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    calls = []
    def function(value):
        calls.append(True)
        hidden = value.sin()
        if len(calls) > 1:
            hidden = torch.cat((hidden, torch.zeros(256)))[:4]
        return hidden.square()
    y = checkpoint(function, x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    assert not point.prefetch()
    assert point.budget.used == 0
    expected, = torch.autograd.grad(x.sin().square().sum(), (x,))
    actual, = torch.autograd.grad(y.sum(), (x,))
    torch.testing.assert_close(actual, expected)
    assert len(calls) == 3 and point.stats['budget_skips'] == 1


def test_inference_input_uses_on_demand_replay():
    point = Prefetch('default', Budget(1024))
    with torch.inference_mode():
        extra = torch.randn(4)
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: (v + extra).sin(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x, extra)))
    assert not point.prefetch()
    y.sum().backward()
    torch.testing.assert_close(x.grad, (x + extra).cos())


def test_inference_has_no_prefetch_work():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4)
    with torch.no_grad():
        y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                       context_fn=lambda: point.contexts((x,)))
    assert not point.prefetch()
    torch.testing.assert_close(y, x.sin().square())
    assert point.budget.used == 0


def test_prefetch_point_cannot_alias_two_live_forwards():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    with pytest.raises(RuntimeError, match='one forward invocation'):
        checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))


def test_higher_order_rejected_without_leaking_prefetch_budget():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    assert point.prefetch()
    with pytest.raises(RuntimeError, match='first-order'):
        torch.autograd.grad(y.sum(), x, create_graph=True)
    assert point.budget.used == 0


def test_nested_checkpoint_prefetch_rejected():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    with pytest.raises(RuntimeError, match='nested'):
        checkpoint(lambda value: checkpoint(lambda v: v.sin().square(), value,
                   use_reentrant=False, context_fn=lambda: point.contexts((value,))),
                   x, use_reentrant=False)


def test_partial_backward_releases_cache_and_retained_graph_recomputes():
    x = torch.randn(8, requires_grad=True)
    point = Prefetch('default', Budget(1 << 20))
    calls = []

    def function(value):
        calls.append(True)
        return value.sin().square(), value.cos().square()

    first, second = checkpoint(function, x, use_reentrant=False,
                               context_fn=lambda: point.contexts((x,)))
    assert point.prefetch()
    dx, = torch.autograd.grad(first.sum(), x, retain_graph=True)
    torch.testing.assert_close(dx, 2 * x.sin() * x.cos())
    assert point.budget.used == 0 and len(calls) == 2
    dx, = torch.autograd.grad(second.sum(), x)
    torch.testing.assert_close(dx, -2 * x.sin() * x.cos())
    assert point.budget.used == 0 and len(calls) == 3


def test_discarded_forward_does_not_depend_on_cyclic_gc_for_budget_release():
    x = torch.randn(16, requires_grad=True)
    budget = Budget(1 << 20)
    point = Prefetch('default', budget)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    assert point.prefetch() and budget.used
    del y, point
    assert budget.used == 0


def test_abandoned_frame_releases_budget_while_launch_point_stays_alive():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))
    assert point.prefetch() and point.budget.used
    del y
    assert point.frame_ref() is None
    assert point.budget.used == 0


def test_missing_backend_capture_is_rejected():
    point = Prefetch('default', Budget(1024))
    with pytest.raises(RuntimeError, match='did not capture'):
        with point:
            pass


def test_missing_backward_readiness_is_rejected_before_replay():
    point = Prefetch('default', Budget(1024))
    x = torch.randn(4, requires_grad=True)
    y = checkpoint(lambda v: v.sin().square(), x, use_reentrant=False,
                   context_fn=lambda: point.contexts((x,)))

    class BrokenAnchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.point = capture_async_backward()
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.point.submitted()
            return grad

    with point:
        result = BrokenAnchor.apply(y)
    with pytest.raises(RuntimeError, match='input readiness'):
        result.sum().backward()
    assert point.budget.used == 0 and point.stats['launched'] == 0

@pytest.mark.parametrize('device, handle, waits', [
    ('cuda:0', 7, []), ('cuda:0', 8, ['forward', 'ready']),
    ('cuda:1', 7, ['forward', 'ready']),
])
def test_prefetch_preserves_cross_stream_waits_and_budget_event(monkeypatch, device, handle, waits):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from nnscaler.runtime.checkpoint_prefetch import Prefetch

    waited, recorded = [], []
    caller = SimpleNamespace(device=torch.device('cuda:0'), cuda_stream=7, wait_event=waited.append)
    source = SimpleNamespace(device=torch.device(device), cuda_stream=handle)

    class Event:
        def record(self, stream):
            recorded.append((self, stream))

    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *_: caller)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    point = Prefetch('default', 1024)
    point.cuda = point.replaying = True
    point.device = caller.device
    point.forward_done, point.ready = 'forward', 'ready'
    point.forward_stream = point.ready_stream = source
    with torch.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: v):
        with point.recompute_context():
            pass
    assert recorded == [(point.done, caller)]
    point.finish_forward()
    assert waited == waits
    point.done_stream = None
    point.finish_forward()
    assert waited == [*waits, point.done]
