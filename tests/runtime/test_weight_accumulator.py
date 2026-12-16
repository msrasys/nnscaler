# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nnscaler import WeightGradientAccumulator, prepare_weight_backward


class CommunicationAnchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order):
        from nnscaler.runtime.backward import capture_async_backward
        ctx.point = capture_async_backward()
        ctx.order = order
        return x * 2

    @staticmethod
    def backward(ctx, dy):
        if ctx.point is not None:
            ctx.point.record_ready()
        ctx.order.append('communication')
        return dy * 2, None


@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('only_weight', [False, True])
def test_deferred_weights_follow_communication_without_changing_gradients(recompute, only_weight):
    torch.manual_seed(173)
    w = torch.nn.Parameter(torch.randn(4, 6))
    ref_w = w.detach().clone().requires_grad_()
    x = torch.randn(5, 4, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    order = []
    region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
    controlled = region.after_backward(x)
    with region.backward_point():
        h = CommunicationAnchor.apply(controlled, order)

    def compute(h):
        with region.compute():
            return fragment(h, w, order)

    y = checkpoint(compute, h, use_reentrant=False) if recompute else compute(h)
    region.close_forward()
    expected = (ref_x * 2) @ ref_w
    if only_weight:
        actual_grads = torch.autograd.grad(y.square().sum(), (w,))
        expected_grads = torch.autograd.grad(expected.square().sum(), (ref_w,))
        torch.testing.assert_close(actual_grads, expected_grads)
        assert x.grad is w.grad is None
    else:
        y.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, ref_x.grad)
        torch.testing.assert_close(w.grad, ref_w.grad)
    assert len(order) == 2 and order[0] == 'communication' and isinstance(order[1], int)
    assert not region.tasks


def test_deferred_pruned_weights_release_inputs_without_running_callbacks():
    x = torch.randn(5, 4, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(4, 6))
    order = []
    region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
    h = CommunicationAnchor.apply(region.after_backward(x), order)
    with region.operator():
        y = fragment(h, w, order)
    dx, = torch.autograd.grad(y.sum(), (x,))
    torch.testing.assert_close(dx, torch.ones_like(y) @ w.t() * 2)
    assert order == ['communication'] and w.grad is None and not region.tasks


def test_failed_backward_releases_deferred_weights_and_can_retry():
    x = torch.randn(5, 4, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(4, 6))
    order = []
    region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
    controlled = region.after_backward(x)
    with region.backward_point():
        h = CommunicationAnchor.apply(controlled, order)
    with region.operator():
        y = fragment(h, w, order)

    def abort(grad):
        assert any(task.pending for task in region.tasks.values())
        raise RuntimeError('failed before weight publication')

    hook = h.register_hook(abort)
    with pytest.raises(RuntimeError, match='failed before weight publication'):
        torch.autograd.grad(y.sum(), (x, w), retain_graph=True)
    hook.remove()
    assert not region.tasks and not order
    actual = torch.autograd.grad(y.sum(), (x, w))
    expected = torch.autograd.grad(((x * 2) @ w).sum(), (x, w))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('requested', ['input', 'weight', 'both'])
def test_caller_submits_only_live_weights_before_result_wait(requested):
    class Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            from nnscaler.runtime.backward import capture_async_backward
            ctx.point = capture_async_backward()
            return x * 2

        @staticmethod
        def backward(ctx, dy):
            ctx.point.record_ready()
            order.append('submit')
            ctx.point.submitted()
            order.append('wait')
            return dy * 2

    x = torch.randn(5, 4, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(4, 6))
    order = []
    region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
    controlled = region.after_backward(x)
    with region.backward_point():
        h = Anchor.apply(controlled)
    with region.operator():
        actual = fragment(h, w, order)
    expected = (x * 2) @ w
    inputs = {'input': (x,), 'weight': (w,), 'both': (x, w)}[requested]
    for keep in (True, False):
        order.clear()
        observed = torch.autograd.grad(actual.sum(), inputs, retain_graph=keep)
        reference = torch.autograd.grad(expected.sum(), inputs, retain_graph=keep)
        torch.testing.assert_close(observed, reference)
        assert x.grad is w.grad is None and not region.tasks
        if requested == 'input':
            assert order == ['submit', 'wait']
        else:
            assert len(order) == 3 and order[0] == 'submit' and isinstance(order[1], int) and order[2] == 'wait'


def test_caller_parameter_preparation_does_not_select_another_stream(monkeypatch):
    from nnscaler.runtime.stream import parameter_gradient_stream, register_parameter_stream

    class Parameter:
        device = torch.device('cuda:0')

    def unexpected(*args):
        pytest.fail('A caller-bound parameter must not select a CUDA stream')

    weight = Parameter()
    register_parameter_stream(weight, 'default')
    monkeypatch.setattr(torch.cuda, 'default_stream', unexpected)
    monkeypatch.setattr(torch.cuda, 'stream', unexpected)
    with parameter_gradient_stream(weight):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('existing_leaf', [False, True])
def test_external_caller_respects_existing_or_new_leaf_stream(existing_leaf):
    from nnscaler.runtime.stream import register_parameter_stream

    device_default = torch.cuda.default_stream()
    caller = torch.cuda.Stream()
    with torch.cuda.stream(device_default):
        weight = torch.nn.Parameter(torch.ones(3, device='cuda'))
        prior = torch.autograd.graph.get_gradient_edge(weight).node if existing_leaf else None
    register_parameter_stream(weight, 'default')
    caller.wait_stream(device_default)
    observed = []
    with torch.cuda.stream(caller):
        region = WeightGradientAccumulator('default', (weight,), defer_until_backward=True)
        leaf = torch.autograd.graph.get_gradient_edge(weight).node
        assert prior is None or prior is leaf
        leaf.register_prehook(lambda grads: observed.append(torch.cuda.current_stream().cuda_stream))
        region.aliases[0].sum().backward()
        torch.testing.assert_close(weight.grad, torch.ones_like(weight))
    assert region.stream == caller
    assert observed == [(device_default if existing_leaf else caller).cuda_stream]


def test_early_anchor_failure_releases_deferred_aliases_with_gc_disabled():
    import gc
    from nnscaler.runtime.weight_accumulator import weight_backward_scopes
    references = []
    enabled = gc.isenabled()

    def fail():
        with weight_backward_scopes() as regions:
            w = torch.nn.Parameter(torch.randn(4, 6))
            region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
            regions.append(region)
            references.append(weakref.ref(region))
            region.after_backward(torch.randn(5, 4, requires_grad=True))
            raise ValueError('anchor failed before compute')

    try:
        gc.disable()
        try:
            fail()
        except ValueError:
            pass
        assert references[0]() is None
    finally:
        if enabled:gc.enable()


def test_successful_forward_scope_checks_an_unbound_fragment():
    from nnscaler.runtime.weight_accumulator import weight_backward_scopes

    with pytest.raises(RuntimeError, match='Every accumulator parameter must be bound'):
        with weight_backward_scopes() as regions:
            w = torch.nn.Parameter(torch.ones(4))
            region = WeightGradientAccumulator('default', (w,), defer_until_backward=True)
            regions.append(region)
            region.after_backward(torch.ones(4, requires_grad=True))
    assert not region.aliases


class FragmentLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, binding, records, kind, delay):
        ctx.save_for_backward(x, weight)
        ctx.binding, ctx.records, ctx.kind, ctx.delay = binding, records, kind, delay
        return x @ weight

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = dy @ weight.t()
        if ctx.binding is None:
            return dx, x.float().t() @ dy.float(), None, None, None, None

        def direct(outputs):
            if outputs is None:
                outputs = (torch.zeros_like(weight, dtype=torch.float32),)
            if ctx.delay:
                torch.cuda._sleep(ctx.delay)
            ctx.records.append(outputs[0].data_ptr())
            outputs[0].addmm_(x.float().t(), dy.float())
            if ctx.kind == 'failure':
                raise ValueError('backend failure')
            if ctx.kind == 'replace':
                return (outputs[0].clone(),)
            if ctx.kind == 'shape':
                return (outputs[0].resize_(1),)
            return outputs

        if ctx.kind == 'legacy':
            ctx.binding.defer(lambda: (x.float().t() @ dy.float(),), (x, dy))
        else:
            ctx.binding.accumulate(direct, (x, dy))
        return dx, None, None, None, None, None


def fragment(x, weight, records, kind='direct', delay=0):
    binding = prepare_weight_backward((weight,))
    return FragmentLinear.apply(
        x,
        weight if binding is None else binding.parameters[0],
        binding,
        records,
        kind,
        delay,
    )


def run(xs, weight, records, *, recompute=False, kind='direct', delay=0):
    region = WeightGradientAccumulator('accumulator_test', (weight,))

    def compute(x):
        with region.compute():
            return fragment(x, weight, records, kind, delay)

    with region:
        outputs = [checkpoint(compute, x, use_reentrant=False) if recompute else compute(x) for x in xs]
    return outputs, region


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('recompute', [False, True])
def test_grads_accumulate_across_microbatches_and_reset(device, recompute):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from nnscaler.runtime.stream import register_parameter_stream
    w = torch.nn.Parameter(torch.randn(4, 6, device=device))
    register_parameter_stream(w, 'accumulator_test')
    ref = w.detach().clone().requires_grad_()
    for step in range(3):
        w.grad = ref.grad = None
        for micro in range(3):
            x = torch.randn(5, 4, device=device, requires_grad=True)
            rx = x.detach().clone().requires_grad_()
            records = []
            ys, region = run([x[:2], x[2:]], w, records, recompute=recompute)
            (sum(y.square().sum() for y in ys) + .3 * w.square().sum()).backward()
            ((rx @ ref).square().sum() + .3 * ref.square().sum()).backward()
            torch.testing.assert_close(w.grad, ref.grad)
            torch.testing.assert_close(x.grad, rx.grad)
            assert len(records) == 2 and records[0] == records[1]
            assert not region.tasks


@pytest.mark.parametrize('hooked', [False, True])
def test_leaf_grads_preserve_partial_backward_and_tensor_hooks(hooked):
    w = torch.nn.Parameter(torch.randn(4, 6))
    x = torch.randn(5, 4, requires_grad=True)
    seen = []
    if hooked:
        w.register_hook(lambda grad: seen.append(grad.clone()))
    ys, region = run([x], w, [])
    expected = x.detach().t() @ torch.ones_like(ys[0])
    dw, = torch.autograd.grad(ys[0].sum(), (w,), retain_graph=True)
    torch.testing.assert_close(dw, expected)
    assert w.grad is None
    dx, = torch.autograd.grad(ys[0].sum(), (x,), retain_graph=True)
    torch.testing.assert_close(dx, torch.ones_like(ys[0]) @ w.detach().t())
    assert w.grad is None
    ys[0].sum().backward()
    torch.testing.assert_close(w.grad, expected)
    assert len(seen) == (2 if hooked else 0)
    assert not region.tasks


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('kind', ['adopted', 'existing', 'grad', 'grad_multiple_inputs'])
@pytest.mark.parametrize('external_caller', [False, True])
@pytest.mark.parametrize('stream', ['accumulator_test', 'default'])
def test_grads_survive_caller_reads_after_zero_grad(kind, external_caller, stream):
    from nnscaler.runtime.stream import register_parameter_stream

    w = torch.nn.Parameter(torch.randn(128, 128, device='cuda'))
    register_parameter_stream(w, stream)
    x = torch.randn(256, 128, device='cuda', requires_grad=True)
    order = []
    forward = torch.cuda.current_stream()
    caller = torch.cuda.Stream() if external_caller else forward
    if stream == 'default':
        region = WeightGradientAccumulator(stream, (w,), defer_until_backward=True)
        controlled = region.after_backward(x)
        with region.backward_point():
            h = CommunicationAnchor.apply(controlled, order)
        with region.operator():
            output = fragment(h, w, order)
    else:
        (output,), region = run([x], w, order)
    loss = output.sum()
    region.stream.wait_stream(forward)
    if kind == 'existing':
        with torch.cuda.stream(region.stream):
            w.grad = torch.ones_like(w)
    if kind == 'grad_multiple_inputs':
        # The aggregate captured by autograd.grad can own different storage
        # from the gradient published by the cooperative edge.
        with torch.cuda.stream(region.stream):
            extra = (w * 0.3).sum()
        forward.wait_stream(region.stream)
        loss = loss + extra
    caller.wait_stream(region.stream)
    caller.wait_stream(forward)
    with torch.cuda.stream(caller):
        if kind.startswith('grad'):
            grad, = torch.autograd.grad(loss, (w,))
            assert w.grad is None
        else:
            loss.backward()
            grad = w.grad
        expected = grad.cpu()
        torch.cuda._sleep(50_000_000)
        read = grad.clone()
        w.grad = None
        del grad
    del output, loss
    scratch = []
    for producer in {region.stream, forward} - {caller}:
        with torch.cuda.stream(producer):
            scratch.extend(torch.empty_like(w).fill_(float('nan')) for _ in range(32))
    with torch.cuda.stream(caller):
        torch.testing.assert_close(read.cpu(), expected)
    assert not region.tasks and not w._backward_hooks


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('staged', [False, True])
def test_autograd_grad_second_leaf_survives_caller_read(staged):
    from nnscaler.runtime.stream import register_parameter_stream

    x = torch.ones(128, 128, device='cuda')
    first, second = (torch.nn.Parameter(torch.ones_like(x)) for _ in range(2))
    for parameter in (first, second):
        register_parameter_stream(parameter, 'partial-weights')
    with WeightGradientAccumulator('partial-weights', (first, second)) as region:
        if staged:
            output = fragment(x, first, []) + fragment(x, second, [])
        else:
            left, right = prepare_weight_backward((first, second)).parameters
            output = x @ (left + right)
    forward = torch.cuda.current_stream()
    region.stream.wait_stream(forward)
    with torch.cuda.stream(region.stream):
        # Native and cooperative contributions can be merged into new storage.
        extra = (second * 0.25).sum()
    forward.wait_stream(region.stream)
    loss = output.sum() + extra
    caller = torch.cuda.Stream()
    caller.wait_stream(forward)
    with torch.cuda.stream(caller):
        grad, = torch.autograd.grad(loss, (second,))
        torch.cuda._sleep(50_000_000)
        read = grad.clone()
        del grad
    del loss, output, extra
    scratch = []
    for stream in (region.stream, forward):
        with torch.cuda.stream(stream):
            scratch.extend(torch.empty_like(x).fill_(float('nan')) for _ in range(32))
    with torch.cuda.stream(caller):
        torch.testing.assert_close(read, torch.full_like(read, 128.25), rtol=0, atol=0)
    assert first.grad is second.grad is None
    assert not first._backward_hooks and not second._backward_hooks and not region.tasks


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('also_stage', [False, True])
def test_native_empty_expert_gradient_uses_same_caller_handoff(also_stage):
    from nnscaler.runtime.stream import register_parameter_stream

    class EmptyExpert(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            ctx.shape = weight.shape
            return x

        @staticmethod
        def backward(ctx, dy):
            # A zero derivative with no staged dW. AccumulateGrad materializes
            # this expanded value on the leaf's own stream.
            return dy, dy.new_zeros(()).expand(ctx.shape)

    w = torch.nn.Parameter(torch.ones(128, 128, device='cuda'))
    v = torch.nn.Parameter(torch.ones_like(w)) if also_stage else None
    x = torch.ones_like(w, requires_grad=True)
    name = 'empty-expert-weights'
    params = (w, v) if also_stage else (w,)
    for p in params:
        register_parameter_stream(p, name)
    with WeightGradientAccumulator(name, params) as region:
        binding = prepare_weight_backward((w,))
        out = EmptyExpert.apply(x, binding.parameters[0])
        if also_stage:
            out = out + fragment(x, v, [])
    out.sum().backward()
    torch.cuda._sleep(50_000_000)
    read = w.grad.clone()
    w.grad = None
    del out
    with torch.cuda.stream(region.stream):
        scratch = [torch.empty_like(w).fill_(float('nan')) for _ in range(32)]
    torch.testing.assert_close(read, torch.zeros_like(read))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_partial_cuda_publication_removes_capture_hook_when_engine_aborts():
    w = torch.nn.Parameter(torch.ones(8, 8, device='cuda'))
    x = torch.ones_like(w, requires_grad=True)
    (out,), region = run([x], w, [])
    loss = out.sum()
    def abort(grad):
        raise RuntimeError('stop at leaf')

    handle = w.register_hook(abort)
    with pytest.raises(RuntimeError, match='stop at leaf'):
        torch.autograd.grad(loss, (w,), retain_graph=True)
    assert list(w._backward_hooks.values()) == [abort]
    handle.remove()
    dx, = torch.autograd.grad(loss, (x,), retain_graph=True)
    dw, = torch.autograd.grad(loss, (w,))
    torch.testing.assert_close(dx, torch.full_like(x, 8))
    torch.testing.assert_close(dw, torch.full_like(w, 8))
    assert not region.tasks and not w._backward_hooks and w.grad is None


@pytest.mark.parametrize('kind', ['direct', 'legacy'])
@pytest.mark.parametrize('recompute', [False, True])
def test_fragment_gradients_publish_once_and_support_repeated_backward(kind, recompute):
    torch.manual_seed(7)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    ref_weight = weight.detach().clone().requires_grad_()
    xs = [torch.randn(n, 4, requires_grad=True) for n in (3, 5, 2)]
    refs = [x.detach().clone().requires_grad_() for x in xs]
    records, hooks = [], []
    weight.register_post_accumulate_grad_hook(lambda p: hooks.append(p.grad.clone()))
    actual, region = run(xs, weight, records, recompute=recompute, kind=kind)
    expected = [x @ ref_weight for x in refs]
    for iteration in range(2):
        sum(y.square().sum() for y in actual).backward(retain_graph=iteration == 0)
        sum(y.square().sum() for y in expected).backward(retain_graph=iteration == 0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(weight.grad, ref_weight.grad)
        for x, ref in zip(xs, refs):
            torch.testing.assert_close(x.grad, ref.grad)
        assert not region.tasks
        if kind == 'direct':
            assert len(set(records[3 * iteration : 3 * (iteration + 1)])) == 1
    assert len(hooks) == 2


def test_pruned_parameter_edges_do_not_accumulate_and_release_the_region():
    x = torch.randn(4, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    actual, region = run([x], weight, [])
    (dx,) = torch.autograd.grad(actual[0].sum(), (x,))
    torch.testing.assert_close(dx, torch.ones_like(actual[0]) @ weight.t())
    assert weight.grad is None and not region.tasks
    reference = weakref.ref(region)
    del actual, region
    assert reference() is None


def test_live_forwards_have_separate_buffers():
    weight = torch.nn.Parameter(torch.randn(4, 6))
    ref_weight = weight.detach().clone().requires_grad_()
    inputs = [torch.randn(5, 4, requires_grad=True) for _ in range(2)]
    records = [[], []]
    calls = [run([x], weight, record) for x, record in zip(inputs, records)]
    sum(outputs[0].sum() for outputs, _ in calls).backward()
    sum((x.detach() @ ref_weight).sum() for x in inputs).backward()
    torch.testing.assert_close(weight.grad, ref_weight.grad)
    assert records[0][0] != records[1][0]
    assert all(not region.tasks for _, region in calls)


@pytest.mark.parametrize(
    'kind,match',
    [('failure', 'backend failure'), ('replace', 'preserve'), ('shape', 'preserve')],
)
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
@pytest.mark.parametrize('prior_microbatch', [False, True])
def test_failed_callbacks_do_not_publish_partial_buffers(kind, match, device, prior_microbatch):
    from nnscaler.runtime.stream import register_parameter_stream

    x = torch.ones(3, 2, device=device, requires_grad=True)
    weight = torch.nn.Parameter(torch.ones(2, 2, device=device))
    register_parameter_stream(weight, 'default')
    leaf = torch.autograd.graph.get_gradient_edge(weight).node

    def graph(kind):
        order = []
        # Old generated packages pass this keyword and must preserve prior gradients too.
        region = WeightGradientAccumulator('default', (weight,), defer_until_backward=True,
                                           direct_parameter_grads=True)
        controlled = region.after_backward(x)
        with region.backward_point():
            h = CommunicationAnchor.apply(controlled, order)
        with region.operator():
            return fragment(h, weight, order, kind=kind), region

    if prior_microbatch:
        graph('direct')[0].sum().backward()
    prior = weight.grad
    actual, region = graph(kind)
    with pytest.raises((ValueError, RuntimeError), match=match):
        actual.sum().backward()
    assert not region.tasks and region.failed
    assert weight.grad is prior
    if prior_microbatch:
        torch.testing.assert_close(prior, torch.full_like(weight, 6))
    graph('direct')[0].sum().backward()
    torch.testing.assert_close(weight.grad, torch.full_like(weight, 12 if prior_microbatch else 6))
    assert torch.autograd.graph.get_gradient_edge(weight).node is leaf


def test_forward_scope_rejects_reuse_and_unbound_parameters():
    from nnscaler.runtime.checkpoint_stream import forward_replay_scope

    x = torch.randn(4, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    _, region = run([x], weight, [])
    with pytest.raises(RuntimeError, match='one forward'):
        with region:
            pass
    with forward_replay_scope((x, weight)), pytest.raises(RuntimeError, match='one forward'):
        with region.operator():
            pass
    with pytest.raises(RuntimeError, match='must be bound'):
        with WeightGradientAccumulator('unused', (weight,)):
            pass


def test_higher_order_backward_fails_explicitly():
    x = torch.randn(4, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    actual, region = run([x], weight, [])
    with pytest.raises(RuntimeError, match='first-order'):
        torch.autograd.grad(actual[0].sum(), (x, weight), create_graph=True)
    assert not region.tasks


def test_reducer_counts_one_contribution_for_multiple_fragments():
    from unittest.mock import Mock
    from nnscaler.runtime.adapter.reducer import Reducer
    from ..utils import mock_reducer_env

    with mock_reducer_env(0, 2):
        weight = torch.nn.Parameter(torch.randn(4, 6))
        ref_weight = torch.nn.Parameter(weight.detach().clone())
        reducer = Reducer([0, 1], async_op=True)
        reducer.add_param(weight)
        reducer.build_buckets()
        reducer.set_async_grad_expected_counts({weight: 2})
        bucket = reducer.buckets[0]
        bucket._launch_async_reduce = Mock()
        for step in range(2):
            x = torch.randn(8, 4, requires_grad=True)
            rx = x.detach().clone().requires_grad_()
            outputs, region = run([x[:3], x[3:]], weight, [])
            (sum(y.square().sum() for y in outputs) + weight.square().sum() * 0.3).backward()
            ((rx @ ref_weight).square().sum() + ref_weight.square().sum() * 0.3).backward()
            offset = bucket._pofset[weight]
            actual = bucket._contiguous_grads[offset : offset + weight.numel()].view_as(weight)
            torch.testing.assert_close(actual, ref_weight.grad)
            torch.testing.assert_close(x.grad, rx.grad)
            assert bucket._async_seen_param_cnt[weight] == step + 1
            assert bucket._launch_async_reduce.call_count == int(step == 1)
            assert weight.grad is None and not region.tasks


def test_disabled_grad_mode_uses_the_backend_ordinary_path(monkeypatch):
    weight = torch.nn.Parameter(torch.randn(4, 6))
    monkeypatch.setattr(torch._C, '_current_graph_task_id', None)
    with pytest.raises(RuntimeError, match='requires PyTorch autograd graph-task support'):
        WeightGradientAccumulator('test', (weight,))
    x = torch.randn(3, 4, requires_grad=True)
    records = []
    with torch.no_grad():
        outputs, region = run([x], weight, records)
        torch.testing.assert_close(outputs[0], x @ weight)
    assert not outputs[0].requires_grad and not region.enabled and not region.tasks and not records


def test_frozen_backend_parameter_has_no_accumulation_buffer():
    class Mixed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, live, frozen, binding):
            ctx.save_for_backward(x, live, frozen)
            ctx.binding = binding
            return x @ (live + frozen)

        @staticmethod
        def backward(ctx, dy):
            x, live, frozen = ctx.saved_tensors

            def weight(outputs):
                assert outputs[1] is None
                outputs[0].addmm_(x.t(), dy)
                return outputs

            ctx.binding.accumulate(weight, (x, dy))
            return dy @ (live + frozen).t(), None, None, None

    x = torch.randn(4, 3, requires_grad=True)
    live = torch.nn.Parameter(torch.randn(3, 5))
    frozen = torch.nn.Parameter(torch.randn(3, 5), requires_grad=False)
    with WeightGradientAccumulator('mixed', (live,)) as region:
        binding = prepare_weight_backward((live, frozen))
        y = Mixed.apply(x, *binding.parameters, binding)
    y.sum().backward()
    torch.testing.assert_close(live.grad, x.detach().t() @ torch.ones_like(y))
    assert frozen.grad is None and not region.tasks


@pytest.mark.parametrize('name', ['', None, 1, 'default'])
def test_accumulator_requires_a_named_stream(name):
    with pytest.raises(ValueError, match='named stream'):
        WeightGradientAccumulator(name, (torch.nn.Parameter(torch.ones(2)),))


def test_native_leaf_can_adopt_first_private_weight_buffer():
    weight = torch.nn.Parameter(torch.ones(4, 3))
    x = torch.arange(16.).reshape(4, 4)
    expected = x.t() @ torch.ones(4, 3)
    weight.register_post_accumulate_grad_hook(lambda leaf: None)
    buffers = []
    for step in (1, 2):
        outputs, _ = run([x], weight, buffers)
        outputs[0].sum().backward()
        torch.testing.assert_close(weight.grad, expected * step)
        assert weight.grad.data_ptr() == buffers[0]
    assert buffers[1] != buffers[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_cuda_accumulation_preserves_fp32_parameter_gradients(dtype):
    weight = torch.nn.Parameter(torch.randn(32, 32, device='cuda', dtype=dtype))
    weight.grad_dtype = torch.float32
    xs = [torch.randn(n, 32, device='cuda', dtype=dtype, requires_grad=True) for n in (64, 32)]
    records = []
    ys, region = run(xs, weight, records, recompute=True)
    sum(y.float().sum() for y in ys).backward()
    expected = sum(x.detach().float().t() @ torch.ones_like(y, dtype=torch.float32) for x, y in zip(xs, ys))
    torch.testing.assert_close(weight.grad, expected)
    assert weight.grad.dtype == torch.float32 and len(set(records)) == 1 and not region.tasks


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_input_backward_can_advance_before_weight_work_finishes():
    x = torch.randn(32, 32, device='cuda', requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(32, 32, device='cuda'))
    warm, _ = run([x], weight, [])
    warm[0].sum().backward()
    torch.cuda.synchronize()
    del warm
    x.grad = weight.grad = None
    dx_ready = torch.cuda.Event(enable_timing=True)
    dw_ready = torch.cuda.Event(enable_timing=True)
    outputs, region = run([x], weight, [], delay=20_000_000)
    x.register_hook(lambda grad: dx_ready.record())
    weight.register_post_accumulate_grad_hook(lambda param: dw_ready.record())
    outputs[0].sum().backward()
    torch.cuda.synchronize()
    assert dx_ready.elapsed_time(dw_ready) > 1.0, 'dInput was blocked behind dWeight'
    assert not region.tasks


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_contributors_on_distinct_producer_streams():
    caller = torch.cuda.current_stream()
    producers = [torch.cuda.Stream(), torch.cuda.Stream()]
    weight = torch.nn.Parameter(torch.randn(32, 32, device='cuda'))
    originals = [torch.randn(n, 32, device='cuda', requires_grad=True) for n in (64, 48)]
    outputs, records = [], []
    with WeightGradientAccumulator('multi_producer_weights', (weight,)) as region:
        for value, producer in zip(originals, producers):
            producer.wait_stream(caller)
            with torch.cuda.stream(producer):
                value.record_stream(producer)
                weight.record_stream(producer)
                # The temporary is owned by a producer stream but read by dW.
                outputs.append(fragment(value.sin(), weight, records, delay=1_000_000))
            caller.wait_stream(producer)
            outputs[-1].record_stream(caller)
    sum(output.sum() for output in outputs).backward()
    expected = sum(value.detach().sin().t() @ torch.ones_like(output) for value, output in zip(originals, outputs))
    torch.testing.assert_close(weight.grad, expected)
    assert len(set(records)) == 1 and not region.tasks
