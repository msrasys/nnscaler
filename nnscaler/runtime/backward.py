# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Autograd ordering and temporary values for cooperating CUDA-stream branches."""

from collections import OrderedDict
from contextlib import nullcontext
from threading import local
import weakref

import torch

from .stream import wait_on_other_stream

_active = local()


class _StreamBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.set_materialize_grads(False)
        return value

    @staticmethod
    def backward(ctx, gradient):
        return gradient


class BackwardValue:
    """Transfer tensors between two backwards in one forward invocation.

    Construct on the consuming operator's forward stream. ``put`` records the
    producer's readiness; ``pop`` must run on that original consumer stream.
    Pruned consumer paths release their temporary tensors at GraphTask completion.
    Values must be a tuple of tensors on the declared device.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.consumer = torch.cuda.current_stream(self.device) if self.device.type == 'cuda' else None
        self.pending = {}

    def put(self, values):
        task = torch._C._current_graph_task_id()
        if task < 0 or torch.is_grad_enabled() or self.pending:
            raise RuntimeError('BackwardValue requires one pending first-order backward')
        if not isinstance(values, tuple) or any(
            not isinstance(t, torch.Tensor) or t.device != self.device for t in values
        ):
            raise ValueError('BackwardValue requires tensors on its declared device')
        ready = None
        if self.consumer is not None:
            producer = torch.cuda.current_stream(self.device)
            if producer != self.consumer:
                ready = torch.cuda.Event()
                ready.record(producer)
        self.pending[task] = (values, ready)
        torch.autograd.Variable._execution_engine.queue_callback(lambda: self.pending.pop(task, None))

    def pop(self):
        if self.consumer is not None and torch.cuda.current_stream(self.device) != self.consumer:
            raise RuntimeError('BackwardValue must be read on its original consumer stream')
        values, ready = self.pending.pop(torch._C._current_graph_task_id())
        if ready is not None:
            self.consumer.wait_event(ready)
            for tensor in values:
                tensor.record_stream(self.consumer)
        return values


def _backward_tensors(values):
    pending, seen, result = [values], set(), []
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            result.append(value)
        elif type(value) in (dict, OrderedDict):
            pending.extend(value.keys())
            pending.extend(value.values())
            if type(value) is OrderedDict:
                pending.extend(vars(value).values())
        elif type(value) in (tuple, list, torch.Size):
            pending.extend(value)
        elif isinstance(value, tuple) and hasattr(type(value), '_fields') and not hasattr(value, '__dict__'):
            pending.extend(value)
        elif value is not None and not isinstance(
            value, (bool, int, float, complex, str, bytes, torch.dtype, torch.device)
        ):
            raise TypeError('backward_on requires tensor/builtin-container graph boundaries')
    return result


def backward_boundaries(inputs):
    """Snapshot graph boundaries before codegen releases local input names."""
    return {value.grad_fn for value in _backward_tensors(inputs) if value.grad_fn is not None}


def prioritize_backward(outputs, boundaries):
    """Prioritize a local autograd subgraph without moving any dependency.

    An early forward prefix otherwise retains a lower ready-queue priority
    than intervening work, even after a later anchor releases its controls.
    Reserve a high sequence-number band, preserving order within that band.
    Input graph nodes and leaf accumulators keep their original priorities.
    No backward is started here and no work is queued for another GraphTask.
    """
    if not torch.is_grad_enabled():
        return
    pending = [value.grad_fn for value in _backward_tensors(outputs) if value.grad_fn is not None]
    seen = set()
    priority_band = 1 << 60
    while pending:
        node = pending.pop()
        if node is None or node in seen or node in boundaries:
            continue
        seen.add(node)
        if not hasattr(node, '_sequence_nr') or not hasattr(node, '_set_sequence_nr'):
            raise RuntimeError('backward_on requires PyTorch autograd node priority support')
        sequence = node._sequence_nr()
        # AccumulateGrad has UINT64_MAX priority; already promoted nodes are
        # idempotent. Dependencies still determine when a node becomes ready.
        if sequence < priority_band:
            node._set_sequence_nr(priority_band + sequence)
        pending.extend(parent for parent, _ in node.next_functions)


class BackwardLaunchPoint:
    """Align side backward with the GPU inputs of an asynchronous operation."""

    def __init__(self, streams):
        self.streams = tuple(set(streams))
        self.captured = False
        self.ready = self.ready_stream = None

    def __enter__(self):
        self.previous = getattr(_active, 'backward', None)
        _active.backward = self
        return self

    def __exit__(self, *exc):
        _active.backward = self.previous

    def record_ready(self):
        # Record before the backend inserts its result wait. The host can run
        # far ahead of this event; submission order alone cannot align kernels.
        self.ready_stream = torch.cuda.current_stream()
        self.ready = self.ready_stream.record_event()

    def wait(self, stream=None):
        if self.captured and self.ready is None:
            raise RuntimeError('The async backward did not record its input readiness')
        if self.ready is not None:
            for target in self.streams if stream is None else (stream,):
                wait_on_other_stream(target, self.ready, self.ready_stream)

    def submitted(self):
        """Backend hook after enqueueing communication, before its result wait."""
        pass


class _BackwardLaunchPoints:
    """One backend event can gate independent side regions and checkpoints."""

    def __init__(self, points):
        self.points = tuple(points)

    def record_ready(self):
        stream = torch.cuda.current_stream()
        ready = stream.record_event()
        for point in self.points:
            point.ready, point.ready_stream = ready, stream

    def submitted(self):
        for point in self.points:
            point.submitted()


class _PendingGradients:
    """Keep the backend event and its tensors private until the first consumer."""

    def __init__(self, gradients, wait, stream):
        self.gradients = gradients

        def join():
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                wait()

        # GraphTask completion also joins pruned inputs. The engine can discard
        # its callback on an exception; dropping the callback must then join too.
        self.wait = weakref.finalize(self, join)
        self.wait.atexit = False

    def __call__(self):
        self.wait()
        self.gradients = ()


class _WaitForBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, window, *inputs):
        ctx.window = window
        ctx.set_materialize_grads(False)
        return inputs

    @staticmethod
    def backward(ctx, *gradients):
        pending = ctx.window.pending.pop(torch._C._current_graph_task_id(), None)
        if pending is not None:
            pending.wait()
            gradients, pending.gradients = pending.gradients, ()
        return None, *gradients


class _ReleaseBackwardBranches(torch.autograd.Function):
    @staticmethod
    def forward(ctx, count, *inputs):
        ctx.count = count
        ctx.dependencies = len(inputs) - count
        ctx.set_materialize_grads(False)
        return inputs[:count]

    @staticmethod
    def backward(ctx, *gradients):
        return (None, *gradients, *((None,) * ctx.dependencies))


class CallerBackwardWindow(BackwardLaunchPoint):
    """Release independent caller-stream backwards after the backend submits.

    The private wait node owns every differentiable input edge of the backend.
    Until it runs, autograd receives only undefined gradients. This includes
    its gradient accumulation and broadcast-reduction paths.
    """

    def __init__(self, dependencies):
        super().__init__(())
        self.dependencies = tuple(t for t in dependencies if t.requires_grad)
        self.indices = None
        self.stream = None
        self.pending = weakref.WeakValueDictionary()

    def record_ready(self):
        # The independent work is already ordered on the backend's caller.
        pass

    def bind(self, args):
        if not self.dependencies or not torch.is_grad_enabled():
            return args
        if self.indices is not None:
            raise RuntimeError('A caller backward window belongs to a single backend operation')
        indices = tuple(i for i, t in enumerate(args) if isinstance(t, torch.Tensor) and t.requires_grad)
        if not indices:
            return args
        values = tuple(args[i] for i in indices)
        devices = {t.device for t in (*values, *self.dependencies)}
        if len(devices) != 1:
            raise ValueError('Caller backward windows require a single device')
        device = values[0].device
        self.stream = torch.cuda.current_stream(device) if device.type == 'cuda' else None
        self.indices = indices
        gated = _WaitForBackward.apply(self, *values)
        # The gate is private and has exactly one contributor per slot. Prefer
        # every released branch over joining the backend, irrespective of how
        # recently its forward nodes were constructed.
        gated[0].grad_fn._set_sequence_nr(0)
        controlled = _ReleaseBackwardBranches.apply(len(values), *gated, *self.dependencies)
        self.dependencies = ()
        args = list(args)
        for i, value in zip(indices, controlled):
            args[i] = value
        return args

    def defer(self, wait, gradients):
        task = torch._C._current_graph_task_id()
        if self.indices is None or task < 0 or torch.is_grad_enabled() or torch.is_anomaly_enabled():
            return False
        if self.stream is not None and torch.cuda.current_stream(self.stream.device) != self.stream:
            return False
        if task in self.pending:
            raise RuntimeError('Duplicate async backward result in one graph task')
        pending = _PendingGradients(tuple(gradients[i] for i in self.indices), wait, self.stream)
        self.pending[task] = pending
        torch.autograd.Variable._execution_engine.queue_callback(pending)
        return True


def apply_async_backward(function, *args):
    """Bind the direct tensor inputs of a cooperating autograd Function.

    Call from the public operator before Function.apply, while autograd is
    recording. The backend must use capture_async_backward in forward and
    finish_async_backward at its gradient return boundary.
    """
    point = getattr(_active, 'backward', None)
    while point is not None:
        if isinstance(point, CallerBackwardWindow):
            args = point.bind(args)
            break
        point = point.previous
    return function.apply(*args)


def finish_async_backward(point, wait, gradients):
    """Publish backend gradients after the active computation window.

    A backend that supplies a result event must protect all its inputs and
    outputs through completion, just as for registered forward submissions.
    """
    try:
        if point is not None:
            point.submitted()
            points = point.points if isinstance(point, _BackwardLaunchPoints) else (point,)
            for entry in points:
                if wait is not None and isinstance(entry, CallerBackwardWindow) and entry.defer(wait, gradients):
                    wait = None  # The graph-task-owned input gate now holds the event.
                    return (None,) * len(gradients)
        return gradients
    finally:
        if wait is not None:
            wait()


def capture_async_backward():
    """Capture during backend forward; record_ready() before backward submission."""
    point = getattr(_active, 'backward', None)
    points = []
    while point is not None:
        if point.captured:
            raise RuntimeError('An async backward launch point must identify one backend operation')
        point.captured = True
        points.append(point)
        point = point.previous
    if not points:
        return None
    return points[0] if len(points) == 1 else _BackwardLaunchPoints(points)


class _BackwardOrder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, point, *dependencies):
        ctx.count = len(dependencies)
        ctx.point = point
        ctx.set_materialize_grads(False)
        return value

    @staticmethod
    def backward(ctx, gradient):
        # None completes the autograd dependency without producing a CUDA
        # tensor/event on the communication consumer's blocked stream.
        if ctx.point is not None:
            ctx.point.wait()
        return (gradient, None) + (None,) * ctx.count


def after_backward(value, dependencies, point=None):
    """Let dependency backward nodes become ready after value's downstream work.

    Place this identity on an async anchor's input. Its backward runs after
    that anchor's backward has enqueued communication, and returns no gradient
    along the control edges. It adds no GPU arithmetic or data dependency.
    """
    dependencies = tuple(t for t in dependencies if t.requires_grad)
    if not torch.is_grad_enabled() or not dependencies:
        return value
    if not value.requires_grad:
        raise ValueError('A backward anchor must already have a differentiable input')
    return _BackwardOrder.apply(value, point, *dependencies)
