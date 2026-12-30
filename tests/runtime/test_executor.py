#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import logging
import pytest
import torch

import nnscaler.runtime.executor as executor
from nnscaler.parallel import ComputeConfig
from nnscaler.runtime import _patch_torch
from nnscaler.runtime.executor import Executor


@pytest.fixture(autouse=True)
def clear_executor():
    Executor.clear()
    yield
    Executor.clear()


def _make_linears(dtype=torch.float64):
    reference = torch.nn.Linear(8, 16, dtype=dtype)
    actual = torch.nn.Linear(8, 16, dtype=dtype)
    actual.load_state_dict(reference.state_dict())
    return reference, actual


@pytest.mark.parametrize('requires_grad', [False, True])
def test_adapter_waits_for_async_input(monkeypatch, requires_grad):
    handler = executor._AsyncCommHandler()
    monkeypatch.setattr(executor, '_instance', handler)
    pending = torch.zeros(8)
    events = []

    class Work:
        def wait(self):
            events.append('wait')
            pending.copy_(torch.arange(8, dtype=torch.float32))

    handler.submit(pending, [Work()])

    def adapter(tensor):
        events.append('consume')
        return tensor * 2

    result = Executor.aexecute(adapter, pending, requires_grad=requires_grad)
    assert events == ['wait', 'consume']
    torch.testing.assert_close(result, torch.arange(8, dtype=torch.float32) * 2)
    assert result.requires_grad == requires_grad
    handler.check_clear()


def _submit_gather_like(handler):
    """Mimic all_gather: the handle is the preallocated output, filled by the callback."""
    output = torch.empty(8)
    gathered = [torch.empty(4), torch.empty(4)]

    class Work:
        def wait(self):
            for part in gathered:
                part.copy_(torch.arange(4, dtype=torch.float32))

    def assemble(out):
        with torch.no_grad():
            torch.cat(gathered, out=out)
        return out

    def adapter():
        handler.submit(output, [Work()], assemble)
        return output

    return Executor.aexecute(adapter, requires_grad=True)


def test_async_output_consumed_twice_in_one_call(monkeypatch):
    handler = executor._AsyncCommHandler()
    monkeypatch.setattr(executor, '_instance', handler)
    output = _submit_gather_like(handler)
    assert output.requires_grad
    first, second = Executor.sync_tensors([output, output])
    assert first is output and second is output
    torch.testing.assert_close(output.detach(), torch.arange(4, dtype=torch.float32).repeat(2))
    handler.check_clear()


def test_async_output_shared_across_calls(monkeypatch, caplog):
    handler = executor._AsyncCommHandler()
    monkeypatch.setattr(executor, '_instance', handler)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    output = _submit_gather_like(handler)
    # An adapter consumes the output first; a later segment and its backward
    # must still see the assembled tensor, not a stale placeholder.
    assert Executor.aexecute(lambda t: t, output, requires_grad=False) is output
    loss = Executor.fexecute('seg', lambda x: (x * 2).sum(), output, requires_grad=True)
    with caplog.at_level(logging.WARNING, logger='nnscaler.runtime.executor'):
        grad = Executor.backward('seg', [output], [loss], [torch.ones(())])
    assert "doesn't match" not in caplog.text
    torch.testing.assert_close(loss.detach(), torch.tensor(24.0))
    torch.testing.assert_close(grad, torch.full((8,), 2.0))
    handler.check_clear()
    Executor.check_clear()


def test_split_backward_matches_full_backward():
    torch.manual_seed(0)
    reference, actual = _make_linears()
    input_data = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(4, 16, dtype=torch.float64)

    reference_input = input_data.clone().requires_grad_()
    reference(reference_input).backward(output_grad)

    actual_input = input_data.clone().requires_grad_()
    output = Executor.fexecute('linear', actual, actual_input)
    input_grad = Executor.backward_input(
        'linear', [actual_input], [output], [output_grad], actual.parameters()
    )

    torch.testing.assert_close(input_grad, reference_input.grad)
    assert actual.weight.grad is None
    assert actual.bias.grad is None

    Executor.backward_weight('linear', actual.parameters())

    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    Executor.check_clear()


def test_split_backward_uses_fifo_for_multiple_invocations():
    torch.manual_seed(1)
    reference, actual = _make_linears()
    inputs = [
        torch.randn(4, 8, dtype=torch.float64),
        torch.randn(4, 8, dtype=torch.float64),
    ]
    output_grads = [
        torch.randn(4, 16, dtype=torch.float64),
        torch.randn(4, 16, dtype=torch.float64),
    ]

    reference_inputs = [value.clone().requires_grad_() for value in inputs]
    for input_tensor, output_grad in zip(reference_inputs, output_grads):
        reference(input_tensor).backward(output_grad)

    actual_inputs = [value.clone().requires_grad_() for value in inputs]
    outputs = [Executor.fexecute('linear', actual, value) for value in actual_inputs]
    input_grads = [
        Executor.backward_input(
            'linear', [input_tensor], [output], [output_grad], actual.parameters()
        )
        for input_tensor, output, output_grad in zip(actual_inputs, outputs, output_grads)
    ]

    assert actual.weight.grad is None
    assert actual.bias.grad is None
    Executor.backward_weight('linear', actual.parameters())
    Executor.backward_weight('linear', actual.parameters())

    for input_grad, reference_input in zip(input_grads, reference_inputs):
        torch.testing.assert_close(input_grad, reference_input.grad)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    Executor.check_clear()


def test_split_backward_without_input_gradient():
    torch.manual_seed(2)
    reference, actual = _make_linears()
    input_tensor = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(4, 16, dtype=torch.float64)

    reference(input_tensor).backward(output_grad)

    output = Executor.fexecute('linear', actual, input_tensor)
    input_grad = Executor.backward_input(
        'linear', [], [output], [output_grad], actual.parameters()
    )

    assert input_grad is None
    assert actual.weight.grad is None
    assert actual.bias.grad is None

    Executor.backward_weight('linear', actual.parameters())

    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    Executor.check_clear()


def test_split_backward_with_view_output():
    class ViewLinear(torch.nn.Linear):
        def forward(self, input_tensor):
            return super().forward(input_tensor).view(8, 8)

    torch.manual_seed(3)
    reference = ViewLinear(8, 16, dtype=torch.float64)
    actual = ViewLinear(8, 16, dtype=torch.float64)
    actual.load_state_dict(reference.state_dict())
    input_data = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(8, 8, dtype=torch.float64)

    reference_input = input_data.clone().requires_grad_()
    reference(reference_input).backward(output_grad)

    actual_input = input_data.clone().requires_grad_()
    output = Executor.fexecute('view_linear', actual, actual_input)
    input_grad = Executor.backward_input(
        'view_linear', [actual_input], [output], [output_grad], actual.parameters()
    )
    Executor.backward_weight('view_linear', actual.parameters())

    torch.testing.assert_close(input_grad, reference_input.grad)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    Executor.check_clear()


def test_weight_backward_triggers_accumulate_grad_hook():
    module = torch.nn.Linear(8, 16)
    input_tensor = torch.randn(4, 8, requires_grad=True)
    output_grad = torch.randn(4, 16)
    param_tmp = module.weight.expand_as(module.weight)
    grad_acc = param_tmp.grad_fn.next_functions[0][0]
    hook_calls = []
    handle = grad_acc.register_hook(lambda *args: hook_calls.append(args))

    output = Executor.fexecute('linear', module, input_tensor)
    Executor.backward_input(
        'linear', [input_tensor], [output], [output_grad], module.parameters()
    )
    assert hook_calls == []

    Executor.backward_weight('linear', module.parameters())

    assert len(hook_calls) == 1
    handle.remove()
    Executor.check_clear()


def test_split_backward_applies_backward_pre_hook_once():
    torch.manual_seed(4)
    reference, actual = _make_linears()
    input_data = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(4, 16, dtype=torch.float64)
    hook_calls = []

    reference_input = input_data.clone().requires_grad_()
    reference(reference_input).backward(output_grad * 2)

    def scale_grad(input_tensors, output_tensors, output_grads):
        hook_calls.append(None)
        return input_tensors, output_tensors, [grad * 2 for grad in output_grads]

    Executor.register_backward_pre_hook(scale_grad)
    actual_input = input_data.clone().requires_grad_()
    output = Executor.fexecute('linear', actual, actual_input)
    input_grad = Executor.backward_input(
        'linear', [actual_input], [output], [output_grad], actual.parameters()
    )
    Executor.backward_weight('linear', actual.parameters())

    assert len(hook_calls) == 1
    torch.testing.assert_close(input_grad, reference_input.grad)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    Executor.check_clear()


def test_backward_weight_requires_pending_input_backward():
    module = torch.nn.Linear(8, 16)
    with pytest.raises(RuntimeError, match='No pending weight backward'):
        Executor.backward_weight('linear', module.parameters())


@pytest.mark.parametrize('use_fbw', [False, True])
def test_backward_rejects_missing_input_gradient(use_fbw):
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
            self.aux_weight = torch.nn.Parameter(torch.tensor(3., dtype=torch.float64))

        def forward(self, x, unused):
            return (x * self.weight).sum(), (unused * self.aux_weight).data

    module = Module()
    x = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
    unused = torch.ones(4, 2, dtype=torch.float64).t().requires_grad_()
    loss, _ = Executor.fexecute('unused_input', module, x, unused)
    saved_inputs = [tensor for _, tensor in Executor._detach['unused_input'][0]]

    if use_fbw:
        with pytest.raises(AssertionError, match='got gradient None'):
            Executor.backward_input(
                'unused_input', [x, unused], [loss], [None], module.parameters(),
            )
        assert module.weight.grad is None
        Executor.backward_weight('unused_input', module.parameters())
    else:
        with pytest.raises(AssertionError, match='got gradient None'):
            Executor.backward('unused_input', [x, unused], [loss], [None])
        torch.testing.assert_close(saved_inputs[0].grad, torch.full_like(x, 2))

    assert saved_inputs[1].grad is None
    torch.testing.assert_close(module.weight.grad, torch.tensor(6., dtype=torch.float64))
    assert module.aux_weight.grad is None
    assert x.grad is None and unused.grad is None
    Executor.check_clear()


@pytest.mark.parametrize('use_fbw', [False, True])
@pytest.mark.parametrize('ninputs', [0, 1, 2])
def test_backward_without_output_roots_preserves_state_pairing(use_fbw, ninputs):
    weight = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
    inputs = [
        torch.randn(2, idx + 1, dtype=torch.float64, requires_grad=True)
        for idx in range(ninputs)
    ]
    Executor.fexecute(
        'no_roots', lambda *args: tuple((value * weight).data for value in args),
        *inputs,
    )
    # A segment without gradient roots reports "no gradient" to registered callbacks.
    callback_grads = []
    for tensor in inputs:
        Executor.register_input_grad_callback(tensor, callback_grads.append)
    if use_fbw:
        grads = Executor.backward_input('no_roots', inputs, [], [], [weight])
        assert len(Executor._weight_backward_states['no_roots']) == 1
        Executor.backward_weight('no_roots', [weight])
    else:
        grads = Executor.backward('no_roots', inputs, [], [])

    assert grads is None
    assert weight.grad is None
    assert all(tensor.grad is None for tensor in inputs)
    assert callback_grads == [None] * ninputs
    Executor.check_clear()


@pytest.mark.parametrize('mode', ['full', 'split', 'custom_fbw'])
def test_input_grad_callback_accumulates_consumer_segments(mode):
    weight = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
    outer_input = weight * 3
    outer_input.retain_grad()
    callback_grads = []

    def resume_outer_backward(grad):
        callback_grads.append(grad)
        torch.autograd.backward(outer_input, grad)

    Executor.register_input_grad_callback(outer_input, resume_outer_backward)
    first = Executor.fexecute('first', lambda tensor: tensor * 5, outer_input)
    # A consumer without gradient roots adds nothing to the others' sum.
    Executor.fexecute('rootless', lambda tensor: (tensor * 11).data, outer_input)
    second = Executor.fexecute('second', lambda tensor: tensor * 7, outer_input)
    # custom_fbw wraps a replacement that dispatches through Executor itself;
    # the pending entry must not be accumulated a second time by the wrapper.
    for name, outputs in (('second', [second]), ('rootless', []), ('first', [first])):
        output_grads = [torch.ones_like(output) for output in outputs]
        if mode == 'full':
            Executor.backward(name, [outer_input], outputs, output_grads)
        else:
            with executor.custom_fbw(Executor.backward_input, Executor.backward_weight) \
                    if mode == 'custom_fbw' else torch.enable_grad():
                executor.backward_input(name, [outer_input], outputs, output_grads, [])
                executor.backward_weight(name, [])
        # Only the last pending consumer fires the callback.
        assert len(callback_grads) == (name == 'first')

    torch.testing.assert_close(callback_grads[0], torch.tensor(12., dtype=torch.float64))
    torch.testing.assert_close(weight.grad, torch.tensor(36., dtype=torch.float64))
    # The callback's outer backward retains the grad; Executor must not add a second copy.
    torch.testing.assert_close(outer_input.grad, torch.tensor(12., dtype=torch.float64))
    Executor.check_clear()


@pytest.mark.parametrize('bypass_executor', [False, True])
@pytest.mark.parametrize('callback', [False, True])
@pytest.mark.parametrize('check_coverage', [False, True])
def test_custom_fbw_handles_boundary_grads(check_coverage, callback, bypass_executor):
    leaf = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    boundary = leaf * 2
    boundary.retain_grad()
    weight = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float64))
    reference_weight = weight.detach().clone().requires_grad_()
    reference_input = boundary.detach().clone().requires_grad_()
    (reference_input @ reference_weight).sum().backward()
    output = Executor.fexecute('segment', lambda tensor: tensor @ weight, boundary)
    callbacks = []
    pending = {}

    def custom_input(name, inputs, outputs, grads, weights):
        pairs = Executor._detach[name].pop(0)
        detached_inputs = [tensor for _, tensor in pairs if tensor.requires_grad]
        result = torch.autograd.grad(outputs, detached_inputs, grads, retain_graph=True)
        pending[name] = (outputs, grads)
        return result[0] if len(result) == 1 else result

    def custom_weight(name, weights):
        outputs, grads = pending.pop(name)
        torch.autograd.backward(outputs, grads, inputs=weights)

    def resume(grad):
        callbacks.append(grad)
        boundary.backward(grad)

    # A replacement that consumes _detach itself needs the wrapper to write the
    # retained grad, or dispatch the callback, which then writes it once.
    # One that calls Executor must not get them a second time from the wrapper.
    with executor.custom_fbw(
        custom_input if bypass_executor else Executor.backward_input,
        custom_weight if bypass_executor else Executor.backward_weight,
        check_grad_coverage=check_coverage,
    ):
        # Registration happens inside the context, as in a generated schedule.
        if callback:
            Executor.register_input_grad_callback(boundary, resume)
        grad = executor.backward_input(
            'segment', [boundary], [output], [torch.ones_like(output)], [weight],
        )
        assert len(callbacks) == callback
        assert weight.grad is None
        executor.backward_weight('segment', [weight])
    torch.testing.assert_close(grad, reference_input.grad)
    torch.testing.assert_close(boundary.grad, reference_input.grad)
    if callback:
        torch.testing.assert_close(leaf.grad, reference_input.grad * 2)
    else:
        assert leaf.grad is None
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    Executor.check_clear()


def test_input_grad_callback_rejects_consumer_after_delivery():
    shared = torch.randn(3, requires_grad=True) * 1
    callback_grads = []

    def run_micro_batch():
        output = Executor.fexecute('segment', lambda tensor: tensor * 5, shared)
        Executor.backward('segment', [shared], [output], [torch.ones_like(output)])

    Executor.register_input_grad_callback(shared, callback_grads.append)
    run_micro_batch()
    assert len(callback_grads) == 1
    # Feeding the same tensor to a later micro-batch would lose that gradient.
    with pytest.raises(RuntimeError, match='callback already fired'):
        Executor.fexecute('segment', lambda tensor: tensor * 5, shared)

    # Registering again starts a new round.
    Executor.register_input_grad_callback(shared, callback_grads.append)
    run_micro_batch()
    assert len(callback_grads) == 2

    # A released tensor is forgotten, so a new tensor reusing its id is not rejected.
    del shared
    assert not Executor._delivered_input_grads
    Executor.check_clear()


def test_custom_fbw_survives_reentrant_backward_in_callback():
    first = torch.tensor([3.0], requires_grad=True) * 1
    first.retain_grad()
    second = torch.tensor([4.0], requires_grad=True) * 1
    first_output = Executor.fexecute('first', lambda tensor: tensor * 5, first)
    second_output = Executor.fexecute('second', lambda tensor: tensor * 7, second)

    def run_second_segment(grad):
        # The callback runs another segment's backward through Executor.
        Executor.backward('second', [second], [second_output], [torch.ones(1)])

    with executor.custom_fbw(Executor.backward_input, Executor.backward_weight):
        Executor.register_input_grad_callback(first, run_second_segment)
        executor.backward_input('first', [first], [first_output], [torch.ones(1)], [])
        executor.backward_weight('first', [])
    # The wrapper must still see the first segment as handled by Executor,
    # rather than write the retained grad the callback owns.
    assert first.grad is None
    Executor.check_clear()


def test_custom_fbw_survives_backward_after_delegation():
    weight = torch.nn.Parameter(torch.tensor([2.0]))
    boundary = weight * 3
    other = torch.ones(1, requires_grad=True)
    first = Executor.fexecute('first', lambda tensor: tensor * 5, boundary)
    last = Executor.fexecute('last', lambda tensor: tensor * 11, boundary)
    extra = Executor.fexecute('extra', lambda tensor: tensor * 7, other)
    received = []

    def resume(grad):
        received.append(grad.item())
        boundary.backward(grad)

    def custom_input(name, inputs, outputs, grads, weights):
        result = Executor.backward_input(name, inputs, outputs, grads, weights)
        # Another segment handled after this one must not hide that it was handled.
        Executor.backward('extra', [other], [extra], [torch.ones(1)])
        return result

    Executor.register_input_grad_callback(boundary, resume)
    with executor.custom_fbw(custom_input, Executor.backward_weight):
        executor.backward_input('first', [boundary], [first], [torch.ones(1)], [])
        executor.backward_weight('first', [])
    Executor.backward('last', [boundary], [last], [torch.ones(1)])
    assert received == [5.0 + 11.0]
    assert weight.grad.item() == (5.0 + 11.0) * 3
    Executor.check_clear()


def test_input_grad_callback_releases_registrations_when_callback_raises():
    first = torch.ones(1, requires_grad=True) * 2
    second = torch.ones(1, requires_grad=True) * 3
    nested = torch.ones(1, requires_grad=True) * 4
    output = Executor.fexecute('segment', lambda left, right: left + right, first, second)

    def fail(grad):
        # Unrelated to the failing segment, so it must survive the cleanup.
        Executor.register_input_grad_callback(nested, lambda grad: None)
        raise RuntimeError('outer backward failed')

    Executor.register_input_grad_callback(first, fail)
    Executor.register_input_grad_callback(second, lambda grad: None)
    with pytest.raises(RuntimeError, match='outer backward failed'):
        Executor.backward('segment', [first, second], [output], [torch.ones(1)])
    # ``second`` would never fire, so it no longer holds its tensor and graph.
    assert list(Executor._input_grad_callbacks) == [id(nested)]


@pytest.mark.parametrize('split', [False, True])
def test_input_grad_callback_accumulates_before_reentrant_backward(split):
    first = torch.tensor([1.0], requires_grad=True) * 1
    shared = torch.tensor([1.0], requires_grad=True) * 1
    first_output = Executor.fexecute('first', lambda x, y: x * 2 + y * 3, first, shared)
    second_output = Executor.fexecute('second', lambda y: y * 5, shared)
    shared_grads = []

    def run_second_segment(grad):
        # Runs the other consumer of ``shared`` before the first segment
        # has dispatched ``shared`` itself.
        Executor.backward('second', [shared], [second_output], [torch.ones(1)])

    Executor.register_input_grad_callback(first, run_second_segment)
    Executor.register_input_grad_callback(shared, shared_grads.append)
    if split:
        Executor.backward_input('first', [first, shared], [first_output], [torch.ones(1)], [])
        Executor.backward_weight('first', [])
    else:
        Executor.backward('first', [first, shared], [first_output], [torch.ones(1)])
    # Both segments contribute before the shared callback fires, exactly once.
    assert [grad.item() for grad in shared_grads] == [3.0 + 5.0]
    Executor.check_clear()


def test_check_input_grad_callbacks_fired_rejects_pending_callback():
    # E.g. registered on a rank whose pipeline stage never consumes the tensor.
    tensor = torch.randn(2, requires_grad=True) * 1
    Executor.register_input_grad_callback(tensor, lambda grad: None)
    with pytest.raises(RuntimeError, match='did not fire'):
        Executor.check_input_grad_callbacks_fired()
    # The pending callback is dropped so that the outer graph is released.
    Executor.check_clear()


def test_custom_fbw_rejects_missing_input_grad_for_callback():
    boundary = torch.randn(3, requires_grad=True) * 1
    output = Executor.fexecute('segment', lambda tensor: tensor * 5, boundary)
    Executor.register_input_grad_callback(boundary, lambda grad: None)

    def custom_input(name, inputs, outputs, grads, weights):
        # Drops the input gradient although the segment has gradient roots.
        Executor._detach[name].pop(0)
        return None

    with executor.custom_fbw(custom_input, lambda name, weights: None):
        with pytest.raises(RuntimeError, match='returned no gradient for a retained or callback input'):
            executor.backward_input('segment', [boundary], [output], [torch.ones_like(output)], [])


def test_custom_fbw_restores_module_symbols():
    original_input = executor.backward_input
    original_weight = executor.backward_weight

    def outer_input(*args, **kwargs):
        pass

    def outer_weight(*args, **kwargs):
        pass

    def inner_input(*args, **kwargs):
        pass

    def inner_weight(*args, **kwargs):
        pass

    with pytest.raises(RuntimeError, match='expected'):
        with executor.custom_fbw(outer_input, outer_weight):
            outer_wrapper = executor.backward_input
            assert outer_wrapper.__wrapped__ is outer_input
            assert executor.backward_weight is outer_weight
            with executor.custom_fbw(inner_input, inner_weight):
                assert executor.backward_input.__wrapped__ is inner_input
                assert executor.backward_weight is inner_weight
            assert executor.backward_input is outer_wrapper
            assert executor.backward_weight is outer_weight
            raise RuntimeError('expected')

    assert executor.backward_input is original_input
    assert executor.backward_weight is original_weight


def test_custom_fbw_config_does_not_require_default_backend(monkeypatch):
    monkeypatch.setattr(_patch_torch, 'FBW_SUPPORTED', False)

    config = ComputeConfig(
        plan_ngpus=1,
        runtime_ngpus=1,
        use_end2end=True,
        use_fbw=True,
    )

    assert config.use_fbw


def test_custom_fbw_grad_coverage_accepts_split_gradients():
    stage_input = torch.randn(2, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 4))
    output = stage_input @ weight
    output_grad = torch.ones_like(output)

    def backward_input(name, input_tensors, output_tensors, output_grads, weights):
        torch.autograd.backward(
            output_tensors,
            grad_tensors=output_grads,
            inputs=input_tensors,
            retain_graph=True,
        )
        return input_tensors[0].grad

    def backward_weight(name, weights):
        weight_grad = stage_input.detach().T @ output_grad
        torch.autograd.backward((weight,), grad_tensors=(weight_grad,))

    with executor.custom_fbw(
        backward_input,
        backward_weight,
        check_grad_coverage=True,
    ):
        executor.backward_input(
            'segment', [stage_input], [output], [output_grad], (weight,)
        )
        executor.backward_weight('segment', (weight,))


def _segment_backward(use_fbw, name, inputs, outputs, grads):
    if not use_fbw:
        return Executor.backward(name, inputs, outputs, grads)
    result = Executor.backward_input(name, inputs, outputs, grads, [])
    Executor.backward_weight(name, [])
    return result


@pytest.mark.parametrize('use_fbw', [False, True])
@pytest.mark.parametrize('subset', [False, True])
def test_backward_returns_grads_in_requested_order(use_fbw, subset):
    a = torch.tensor(7., requires_grad=True)
    b = torch.tensor(13., requires_grad=True)
    output = Executor.fexecute('seg', lambda x, y: 2 * x + 5 * y, a, b)
    received = []
    Executor.register_input_grad_callback(a, received.append)
    requested = [b] if subset else [b, a]
    grads = _segment_backward(use_fbw, 'seg', requested, [output], [torch.ones_like(output)])
    if subset:
        assert grads.item() == 5
    else:
        assert tuple(g.item() for g in grads) == (5, 2)
    assert [g.item() for g in received] == [2]
    Executor.check_clear()


@pytest.mark.parametrize('use_fbw', [False, True])
@pytest.mark.parametrize('repeats', [1, 2, 3])
def test_backward_retains_repeated_boundary_input_once(repeats, use_fbw):
    leaf = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    outer_input = leaf * 2
    outer_input.retain_grad()
    reference = outer_input.detach().requires_grad_()

    def segment(*inputs):
        return sum((index + 1) * tensor.sin() for index, tensor in enumerate(inputs))

    # Separate segments accumulate, while repeated arguments within one segment
    # must not multiply the already-accumulated detached input gradient.
    for step in range(2):
        expected = sum(range(1, repeats + 1)) * reference.cos()
        segment(*([reference] * repeats)).sum().backward()
        output = Executor.fexecute('segment', segment, *([outer_input] * repeats))
        grads = _segment_backward(
            use_fbw, 'segment', [outer_input] * repeats, [output], [torch.ones_like(output)],
        )
        for grad in (grads,) if repeats == 1 else grads:
            torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(outer_input.grad, reference.grad)
        assert leaf.grad is None
    Executor.check_clear()


@pytest.mark.parametrize('use_fbw', [False, True])
def test_backward_preserves_retained_outer_input_grad(use_fbw):
    Executor.clear()
    try:
        leaf = torch.randn(4, 3, requires_grad=True)
        outer_input = leaf * 2
        outer_input.retain_grad()

        output = Executor.fexecute('segment', torch.sin, outer_input)
        expected = torch.cos(outer_input)
        actual = _segment_backward(
            use_fbw, 'segment', (outer_input,), (output,), (torch.ones_like(output),),
        )

        assert torch.equal(actual, expected)
        assert torch.equal(outer_input.grad, expected)
        assert leaf.grad is None
        Executor.check_clear()
    finally:
        Executor.clear()


release_storage_test = pytest.mark.skipif(
    not executor._release_storage_enabled,
    reason='release_storage is a no-op on this torch/interpreter (needs torch >= 2.4 and a passing self-check)')


@release_storage_test
@pytest.mark.parametrize('use_fbw', [False, True])
def test_release_storage_keeps_backward_roots(use_fbw):
    if use_fbw and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')
    torch.manual_seed(0)
    reference, actual = _make_linears()
    input_data = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(4, 16, dtype=torch.float64)

    reference_input = input_data.clone().requires_grad_()
    reference(reference_input).backward(output_grad)

    actual_input = input_data.clone().requires_grad_()
    output = Executor.fexecute('linear', actual, actual_input)
    Executor.release_storage(output, actual.weight)
    # shape and autograd graph survive, only the buffer is gone; the placeholder
    # is float8 NaN so a stray reader fails at its op instead of using garbage
    assert output.shape == (4, 16) and output.grad_fn is not None
    assert output.untyped_storage().nbytes() == output.element_size()
    assert output.dtype == torch.float8_e4m3fn and torch.isnan(output).all()
    with pytest.raises((RuntimeError, NotImplementedError)):
        output * 2.0
    # leaves are left alone
    assert actual.weight.untyped_storage().nbytes() == 16 * 8 * actual.weight.element_size()

    if use_fbw:
        input_grad = Executor.backward_input(
            'linear', [actual_input], [output], [output_grad], actual.parameters()
        )
        Executor.backward_weight('linear', actual.parameters())
    else:
        input_grad = Executor.backward('linear', [actual_input], [output], [output_grad])
    Executor.check_clear()
    torch.testing.assert_close(input_grad, reference_input.grad)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    torch.testing.assert_close(actual.bias.grad, reference.bias.grad)
    # the grad shape check still works against the released root
    released = Executor.fexecute('linear', actual, actual_input)
    Executor.release_storage(released)
    with pytest.raises(RuntimeError, match='shape'):
        Executor.backward('linear', [actual_input], [released], [output_grad[:2]])


@release_storage_test
def test_release_storage_unwraps_zero3_backward_hook_views():
    from nnscaler.runtime.function import insert_backward_hook
    torch.manual_seed(0)
    reference, actual = _make_linears()
    input_data = torch.randn(4, 8, dtype=torch.float64)
    output_grad = torch.randn(4, 16, dtype=torch.float64)
    reference_input = input_data.clone().requires_grad_()
    reference(reference_input).backward(output_grad)

    fired = []
    def segment(x):
        # ZeRO-3 codegen wraps the output once per parameter input and runs the
        # segment under `save_params_hooks`, whose pack returns activations as is
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            out = actual(x)
            out = insert_backward_hook(out, lambda: fired.append('weight'))
            return insert_backward_hook(out, lambda: fired.append('bias'))

    actual_input = input_data.clone().requires_grad_()
    output = Executor.fexecute('linear', segment, actual_input)
    assert output._base is not None
    Executor.release_storage(output)
    # both the hook view and the fresh op output behind it are released
    assert output.untyped_storage().nbytes() == output.element_size()
    assert output._base.untyped_storage().nbytes() == output.element_size()
    assert output.shape == output._base.shape == (4, 16)

    input_grad = Executor.backward('linear', [actual_input], [output], [output_grad])
    torch.testing.assert_close(input_grad, reference_input.grad)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad)
    assert fired == ['bias', 'weight']

    # a hooked view whose root base is still saved as another op's input is left alone
    base = actual_input * 2.0
    kept = base * base   # saves `base` as an input
    hooked_view = insert_backward_hook(base.reshape(base.shape), lambda: None)
    Executor.release_storage(hooked_view)
    assert base.untyped_storage().nbytes() == 4 * 8 * base.element_size()
    assert hooked_view.untyped_storage().nbytes() == 4 * 8 * base.element_size()
    del kept


@release_storage_test
def test_release_storage_skips_tensors_held_elsewhere():
    x = torch.randn(4, 3, requires_grad=True)
    nbytes = 4 * 3 * x.element_size()

    # an output that another op saved as its input (same TensorImpl) must survive;
    # e.g. a no-op `contiguous()` returns this very object as the stage output
    y = x * 2.0
    z = y * y             # saves y
    out = y.contiguous()  # same object
    assert out is y
    Executor.release_storage(out)
    assert y.untyped_storage().nbytes() == nbytes
    torch.autograd.backward([z], [torch.ones_like(z)])
    torch.testing.assert_close(x.grad, 8 * x.detach())

    # an output saved only by its own producer (shallow copy) is released and still differentiable
    x.grad = None
    t = torch.tanh(x)
    Executor.release_storage(t)
    assert t.untyped_storage().nbytes() == t.element_size()
    torch.autograd.backward([t], [torch.ones_like(t)])
    torch.testing.assert_close(x.grad, 1 - torch.tanh(x.detach()) ** 2)

    # under saved_tensors_hooks that return the tensor itself (ZeRO-3 save_params_hooks,
    # CPU offloading) the saved output is a Python reference to this very object
    x.grad = None
    with torch.autograd.graph.saved_tensors_hooks(lambda a: a, lambda a: a):
        hooked = torch.tanh(x)
    Executor.release_storage(hooked)
    assert hooked.untyped_storage().nbytes() == nbytes
    torch.autograd.backward([hooked], [torch.ones_like(hooked)])
    torch.testing.assert_close(x.grad, 1 - torch.tanh(x.detach()) ** 2)

    # a second Python name for the same object (e.g. a sibling segment output) keeps it
    first = x * 5.0
    second = first
    Executor.release_storage(first)
    assert first.untyped_storage().nbytes() == nbytes
    del second

    # a view whose base is still named elsewhere leaves both alone
    base = x * 6.0
    view = base.view(3, 4)
    Executor.release_storage(view)
    assert base.untyped_storage().nbytes() == nbytes and view.untyped_storage().nbytes() == nbytes


@release_storage_test
def test_hold_send_keeps_buffer_alive_after_release_storage():
    class _Work:
        def is_completed(self):
            return False
        def wait(self):
            pass

    handler = executor.AsyncCommHandler()
    output = torch.randn(4, 8, requires_grad=True) * 2.0
    data_ptr, nbytes = output.data_ptr(), output.untyped_storage().nbytes()
    handler.hold_send(output, _Work())
    Executor.release_storage(output)
    # the sender's tensor is emptied, but the held alias still owns the real buffer
    assert output.untyped_storage().nbytes() == output.element_size()
    held = handler._send_holds[0][0]
    assert held.data_ptr() == data_ptr and held.untyped_storage().nbytes() == nbytes
    handler.drain_sends()
    handler.check_clear()


def test_release_storage_disabled_is_a_no_op(monkeypatch):
    # torch < 2.4 or a failed interpreter self-check: storage is kept and backward unchanged
    monkeypatch.setattr(executor, '_release_storage_enabled', False)
    x = torch.randn(4, 3, requires_grad=True)
    out = x * 2.0
    Executor.release_storage(out)
    assert out.untyped_storage().nbytes() == 4 * 3 * out.element_size()
    torch.autograd.backward([out], [torch.ones_like(out)])
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


@release_storage_test
@pytest.mark.parametrize('use_fbw', [False, True])
@pytest.mark.parametrize('deallocate', [False, True])
@pytest.mark.parametrize('hook', ['passthrough', 'scale_grads', 'view_outputs', 'view_outputs_inplace', 'scale_outputs'])
def test_release_storage_backward_pre_hook_contract(hook, deallocate, use_fbw):
    # A tensor derived from a released output records the float8 placeholder dtype,
    # so backward from it would truncate the gradient silently;
    # such a hook must fail loudly instead, while changing the grads keeps working.
    if use_fbw and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')

    def backward_pre_hook(inputs, outputs, grads):
        if hook == 'scale_grads':
            grads = [g * 3.0 for g in grads]
        elif hook == 'view_outputs':
            outputs = [out.view_as(out) for out in outputs]
        elif hook == 'view_outputs_inplace':
            # writes into the list it was given, like the built-in loss-scaling hook
            outputs[0] = outputs[0].view_as(outputs[0])
        elif hook == 'scale_outputs':
            outputs = [3.0 * out for out in outputs]
        return inputs, outputs, grads

    Executor.clear()
    try:
        x = torch.ones(4, requires_grad=True)
        output = Executor.fexecute('stage', lambda t: t * 2.0, x)
        # values float8 cannot represent: 1.001 and 1.01 round, 500 overflows
        output_grad = torch.tensor([1.001, 1.01, 500.0, 1e-4])
        Executor.register_backward_pre_hook(backward_pre_hook)
        if deallocate:
            Executor.release_storage(output)

        def run():
            if use_fbw:
                grad = Executor.backward_input('stage', [x], [output], [output_grad], [])
                Executor.backward_weight('stage', [])
                return grad
            return Executor.backward('stage', [x], [output], [output_grad])

        if deallocate and hook in ('view_outputs', 'view_outputs_inplace'):
            # metadata-only ops succeed on the placeholder; the contract check catches them
            with pytest.raises(RuntimeError, match='storage was released'):
                run()
            return
        if deallocate and hook == 'scale_outputs':
            # arithmetic already fails inside the hook, as float8 has no such kernel
            with pytest.raises(NotImplementedError):
                run()
            return
        expected = output_grad * 2.0 * (3.0 if hook in ('scale_grads', 'scale_outputs') else 1.0)
        torch.testing.assert_close(run(), expected)
        Executor.check_clear()
    finally:
        Executor.clear()


@pytest.mark.parametrize('use_fbw', [False, True])
@pytest.mark.parametrize('inplace', [False, True])
@pytest.mark.parametrize('dropped', ['inputs', 'outputs', 'grads'])
def test_backward_pre_hook_must_keep_counts(dropped, inplace, use_fbw):
    if use_fbw and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')

    def backward_pre_hook(inputs, outputs, grads):
        lists = {'inputs': inputs, 'outputs': outputs, 'grads': grads}
        if inplace:
            lists[dropped].pop()
        else:
            lists[dropped] = lists[dropped][:-1]
        return lists['inputs'], lists['outputs'], lists['grads']

    Executor.clear()
    try:
        x = torch.ones(4, requires_grad=True)
        output = Executor.fexecute('stage', lambda t: t * 2.0, x)
        Executor.register_backward_pre_hook(backward_pre_hook)
        with pytest.raises(RuntimeError, match='keep the number'):
            if use_fbw:
                Executor.backward_input('stage', [x], [output], [torch.ones(4)], [])
            else:
                Executor.backward('stage', [x], [output], [torch.ones(4)])
    finally:
        Executor.clear()


@pytest.mark.parametrize('implementation', ['provided', 'full', 'delegate'])
def test_custom_fbw_projects_reordered_subset_and_delivers_extra_callback(implementation):
    if implementation == 'delegate' and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')
    Executor.clear()
    a, b, base, extra = [torch.tensor(1., requires_grad=True) for _ in range(4)]
    c = 2 * base
    c.retain_grad()
    weight = torch.nn.Parameter(torch.tensor(1.))
    callbacks = []
    Executor.register_input_grad_callback(b, callbacks.append)
    y = Executor.fexecute('seg', lambda a, b, c, extra: 2*a + 3*b + 5*c + 11*extra + 13*weight,
                          a, b, c, extra)
    calls = []

    def custom_input(name, inputs, outputs, grads, weights):
        calls.append('input')
        assert [id(t) for t in inputs] == [id(a), id(b), id(c)]
        if implementation == 'delegate':
            return Executor.backward_input(name, inputs, outputs, grads, weights)
        saved = Executor._detach[name].pop(0)
        detached = dict(saved)
        # Old plugins compute all inputs from their own forward state. New
        # ones may compute only the inputs the wrapper passes to them.
        targets = ([t for _, t in saved] if implementation == 'full'
                   else [detached[id(t)] for t in inputs])
        return torch.autograd.grad(outputs, targets, grads, retain_graph=True)

    def custom_weight(name, weights):
        calls.append('weight')
        if implementation == 'delegate':
            Executor.backward_weight(name, weights)
        else:
            torch.autograd.backward(y, inputs=weights)

    with executor.custom_fbw(custom_input, custom_weight, check_grad_coverage=True):
        gc, ga = executor.backward_input('seg', [c, a], [y], [torch.ones_like(y)], [weight])
        assert (gc.item(), ga.item()) == (5, 2)
        assert c.grad.item() == 5
        assert [g.item() for g in callbacks] == [3]
        assert weight.grad is None
        executor.backward_weight('seg', [weight])
    assert calls == ['input', 'weight'] and weight.grad.item() == 13
    Executor.check_clear()


def test_custom_fbw_delivers_callback_without_returning_unrequested_grad():
    Executor.clear()
    x = torch.tensor(1., requires_grad=True)
    events = []
    Executor.register_input_grad_callback(x, events.append)
    y = Executor.fexecute('seg', lambda t: 7*t, x)

    def input_fn(name, inputs, outputs, grads, weights):
        assert len(inputs) == 1 and inputs[0] is x
        saved = dict(Executor._detach[name].pop(0))
        return torch.autograd.grad(outputs, saved[id(x)], grads)[0]

    with executor.custom_fbw(input_fn, lambda n, w: None):
        assert executor.backward_input('seg', [], [y], [torch.ones_like(y)], []) is None
    assert [g.item() for g in events] == [7]
    Executor.check_clear()


@pytest.mark.parametrize('mode', ['full', 'split', 'delegate'])
def test_backward_keeps_gradient_of_input_returned_unchanged(mode):
    if mode != 'full' and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')
    Executor.clear()
    x, y = [torch.tensor(3., requires_grad=True) for _ in range(2)]
    same, doubled = Executor.fexecute('seg', lambda a, b: (a, 2 * b), x, y)
    args = ('seg', [x, y], [same, doubled], [torch.ones_like(same), torch.ones_like(doubled)])
    if mode == 'delegate':
        with executor.custom_fbw(Executor.backward_input, Executor.backward_weight):
            gx, gy = executor.backward_input(*args, [])
            executor.backward_weight('seg', [])
    else:
        gx, gy = _segment_backward(mode == 'split', *args)
    assert (gx.item(), gy.item()) == (1, 2)
    Executor.check_clear()


def test_custom_fbw_returns_one_gradient_for_input_passed_twice():
    Executor.clear()
    x = torch.tensor(1., requires_grad=True)
    y = Executor.fexecute('seg', lambda a, b: 2 * a + 3 * b, x, x)

    def input_fn(name, inputs, outputs, grads, weights):
        assert len(inputs) == 1 and inputs[0] is x
        saved = Executor._detach[name].pop(0)
        return sum(torch.autograd.grad(outputs, list({id(t): t for _, t in saved}.values()), grads))

    with executor.custom_fbw(input_fn, lambda n, w: None):
        assert executor.backward_input('seg', [x], [y], [torch.ones_like(y)], []).item() == 5
    Executor.check_clear()


@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('replace_input', [False, True])
def test_backward_uses_requested_ids_after_pre_hook_reorders_inputs(split, replace_input):
    if split and not _patch_torch.FBW_SUPPORTED:
        pytest.skip('FBW is not supported by this torch version')
    Executor.clear()
    a, b = [torch.tensor(1., requires_grad=True) for _ in range(2)]
    y = Executor.fexecute('seg', lambda x, y: 2*x + 7*y, a, b)
    callbacks = []
    Executor.register_input_grad_callback(a, callbacks.append)

    def reorder(inputs, outputs, grads):
        x, y = inputs
        if replace_input:
            x = x.detach().requires_grad_()
            outputs = [11 * x + 7 * y]
        return [y, x], outputs, grads

    Executor.register_backward_pre_hook(reorder)
    try:
        gb, ga = _segment_backward(split, 'seg', [b, a], [y], [torch.ones_like(y)])
        expected_a = 11 if replace_input else 2
        assert (gb.item(), ga.item()) == (7., expected_a)
        assert [grad.item() for grad in callbacks] == [expected_a]
    finally:
        Executor.register_backward_pre_hook(None)
    Executor.check_clear()
