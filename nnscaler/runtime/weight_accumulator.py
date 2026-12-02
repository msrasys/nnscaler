# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Stream-local gradient accumulation, scoped to one forward and autograd task."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import local
import weakref

import torch
from torch.autograd.function import once_differentiable

from .backward import BackwardLaunchPoint
from .checkpoint_stream import is_forward_replay_input
from .stream import (
    _get_module_stream,
    input_stream_lifetime,
    parameter_gradient_stream,
    parameter_gradient_stream_name,
    parameter_uses_module_stream,
)
from .utils import get_grad_dtype

_active = local()


@contextmanager
def weight_backward_scopes():
    """Close aliases even if an earlier anchor fails before its compute call."""
    regions = []
    try:
        yield regions
    finally:
        for region in regions:
            region.close_forward(failed=True)


class _ParameterGrads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, region, *parameters):
        ctx.region = region
        ctx.set_materialize_grads(False)
        return tuple(parameter.view_as(parameter) for parameter in parameters)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        return (None, *ctx.region.gradients(gradients))


@dataclass
class WeightBackwardBinding:
    region: object
    parameters: tuple
    indices: tuple

    def defer(self, callback, inputs):
        """Callback returns one gradient (or None) per bound parameter."""
        self.region.defer(self.indices, callback, inputs)

    def accumulate(self, callback, inputs):
        """Add one contribution to each supplied parameter-gradient buffer."""
        self.region.accumulate(self.indices, callback, inputs)


@dataclass
class _AccumulationTask:
    buffers: dict = field(default_factory=dict)
    pending: list = field(default_factory=list)
    done: object = None
    direct: set = field(default_factory=set)
    hooks: list = field(default_factory=list)
    caller_matches: bool = True


@dataclass
class _LeafPublication:
    stream: object = None
    gradient: object = None

    @classmethod
    def observe(cls, node, parameter):
        # AccumulateGrad's stream belongs to the existing autograd node and is
        # not exposed by its Python API. A native publication witnesses both
        # the physical stream and the storage used for the next accumulation.
        key = 'nnscaler.caller_weight_publication'
        if key not in node.metadata:
            witness = node.metadata[key] = cls()
            ref = weakref.ref(parameter)

            def published(grad_inputs, grad_outputs):
                leaf = ref()
                if leaf is not None:
                    witness.stream = torch.cuda.current_stream(leaf.device)
                    witness.gradient = weakref.ref(leaf.grad) if leaf.grad is not None else None

            node.register_hook(published)
        return node.metadata[key]


class _CallerWeightLaunch(BackwardLaunchPoint):
    """Submit ready dW on the caller before the backend waits for its result."""

    def __init__(self, region):
        super().__init__((region.stream,) if region.stream is not None else ())
        self.region = weakref.ref(region)
        self.publication_node = weakref.ref(region.aliases[0].grad_fn)

    def record_ready(self):
        if self.streams:
            super().record_ready()
        else:
            self.ready = True  # CPU has no stream event.

    def submitted(self):
        if not self.captured or self.ready is None:
            raise RuntimeError('Caller weight accumulation requires a recorded backward launch')
        region, node = self.region(), self.publication_node()
        if region is None or node is None:
            return
        gid = torch._C._current_graph_task_id()
        task = region.tasks.get(gid)
        # A dInput-only autograd.grad still reaches the communication anchor.
        # The parameter publication node tells us whether its dW is needed.
        if task is None or not task.pending or not torch._C._will_engine_execute_node(node):
            return
        if region.stream is not None and torch.cuda.current_stream(region.device) != region.stream:
            task.caller_matches = False
            self.wait(region.stream)
        region._run_pending(gid, task)


class WeightGradientAccumulator:
    """Combine fragment dWeights on a stream, preserving autograd publication.

    Use as a context manager around cooperative backend calls. The backend
    binds parameters with ``prepare_weight_backward`` and calls
    ``binding.accumulate(callback, inputs)`` from its first-order backward.
    The callback receives zero-initialized private gradient buffers on first use and
    must ADD each contribution, returning those same buffers. Buffer dtypes
    follow each parameter's ``grad_dtype`` (or its dtype when unspecified).

    Existing ``binding.defer`` callbacks also work, with an extra copy into
    the accumulation buffers. Frozen parameters may be passed to the backend,
    but only trainable parameters belong in this region. A callback can receive
    ``None`` for an unbound/frozen parameter; its corresponding return is ignored.

    With ``stream='default'`` a deferred region submits live callbacks on the
    caller when the backward anchor announces submission. Their gradients are
    still published by the ordinary autograd parameter edges.

    ``direct_parameter_grads`` permits adding to an existing native leaf grad
    during a full backward. CUDA parameters require compiler-proven exclusive
    stream affinity. Hooks, reducer parameters and autograd.grad use private
    buffers. Backward tasks must be serialized; custom AccumulateGrad node hooks
    are not supported in this opt-in mode.
    """

    def __init__(self, stream, parameters, *, defer_until_backward=False, direct_parameter_grads=False):
        if type(defer_until_backward) is not bool:
            raise TypeError('defer_until_backward must be a boolean')
        if type(direct_parameter_grads) is not bool:
            raise TypeError('direct_parameter_grads must be a boolean')
        if not isinstance(stream, str) or not stream or (stream == 'default' and not defer_until_backward):
            raise ValueError('Weight accumulation requires a distinct named stream')
        if defer_until_backward and stream != 'default':
            raise ValueError("Anchored dW now runs on the caller. Set stream='default' and regenerate the package.")
        parameters = tuple(parameters)
        if any(
            type(p) not in (torch.Tensor, torch.nn.Parameter) or p.layout != torch.strided or p.is_nested
            for p in parameters
        ):
            raise ValueError('Weight accumulation requires ordinary dense parameters')
        self.originals = tuple(parameters)
        if not self.originals or any(not p.requires_grad for p in self.originals):
            raise ValueError('Weight backward regions require trainable tensor parameters')
        devices = {p.device for p in self.originals}
        if len(devices) != 1:
            raise ValueError('Weight backward regions require one device')
        self.device = next(iter(devices))
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Weight backward supports CPU validation and CUDA execution')
        self.enabled = torch.is_grad_enabled()
        self.deferred = defer_until_backward
        self.direct_parameter_grads = direct_parameter_grads
        self.stream_name = stream
        self.backward_ready = None
        self.anchored = False
        if self.enabled and self.device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Weight backward regions require eager execution')
        self.stream = None
        if self.enabled and self.device.type == 'cuda':
            self.stream = (torch.cuda.current_stream(self.device) if stream == 'default'
                           else _get_module_stream(self.device, stream))
        self.tasks = {}
        if self.enabled and self.stream is not None:
            # Parameter publication must run on the weight stream too. A
            # main-stream autograd node would enqueue a W wait ahead of the
            # unrelated upstream dInput path, undoing the split.
            holds = []
            for parameter in self.originals:
                # Respect compiler-proven mixed/native parameter affinity and
                # preserve any accumulator that already owns reducer hooks.
                context = (
                    parameter_gradient_stream(parameter)
                    if parameter_uses_module_stream(parameter)
                    else torch.cuda.stream(self.stream)
                )
                with context:
                    holds.append(parameter.expand_as(parameter))
            with torch.cuda.stream(self.stream):
                self.aliases = _ParameterGrads.apply(self, *self.originals)
            del holds
        else:
            self.aliases = _ParameterGrads.apply(self, *self.originals) if self.enabled else self.originals
        self.bound_indices = set()
        self.failed = False
        self.forward_closed = False
        self._scope = None

    def after_backward(self, value):
        """Delay dW publication until an earlier async operator's backward.

        Call before that operator's forward, then enter ``backward_point()``
        around it. The operator must use the async-backward readiness protocol.
        Parameter aliases carry only control edges; no communication-result
        wait is imported onto the dW stream.
        """
        from .backward import after_backward, backward_boundaries, prioritize_backward

        if not self.deferred or self.anchored or self.forward_closed:
            raise RuntimeError('A deferred weight region requires exactly one earlier backward anchor')
        self.anchored = True
        if not self.enabled:
            return value
        self.backward_ready = _CallerWeightLaunch(self)
        boundaries = backward_boundaries((value, self.aliases))
        controlled = after_backward(value, self.aliases, self.backward_ready)
        prioritize_backward((controlled,), boundaries)
        prioritize_backward(self.aliases, backward_boundaries(self.originals))
        return controlled

    def backward_point(self):
        return self.backward_ready or nullcontext()

    @contextmanager
    def compute(self):
        previous = getattr(_active, 'compute', None)
        _active.compute = self
        try:
            yield
        finally:
            _active.compute = previous

    @contextmanager
    def operator(self):
        """One cooperative forward call, reused by non-reentrant replay."""
        if not self.forward_closed:
            with self:
                yield
        else:
            if not self._is_replay():
                raise RuntimeError('A weight accumulator owns one forward invocation')
            with self.compute():
                yield

    def _is_replay(self):
        return torch._C._current_graph_task_id() >= 0 or (self.forward_closed and is_forward_replay_input(self))

    def bind(self, parameters):
        recomputing = self._is_replay()
        if self.forward_closed and not recomputing:
            raise RuntimeError('A closed weight accumulator cannot bind another forward')
        if not self.enabled:
            return None
        if not torch.is_grad_enabled():
            raise RuntimeError('Bind weight backward before Function.apply; use non-reentrant checkpointing')
        indices, values = [], []
        for parameter in parameters:
            index = next(
                (i for i, original in enumerate(self.originals) if original is parameter),
                None,
            )
            if index is None and parameter.requires_grad:
                raise ValueError('Backend weight does not match the compiled weight region parameters')
            indices.append(index)
            values.append(parameter if index is None or recomputing else self.aliases[index])
        self.bound_indices.update(i for i in indices if i is not None)
        return WeightBackwardBinding(self, tuple(values), tuple(indices))

    def close_forward(self, failed=False):
        self.aliases = ()  # Break the autograd cycle when automatic GC is disabled.
        self.forward_closed = True
        if self.enabled and not failed and self.deferred and not self.anchored:
            raise RuntimeError('Deferred weight accumulation requires an earlier backward anchor')
        if self.enabled and not failed and len(self.bound_indices) != len(self.originals):
            raise RuntimeError('Every accumulator parameter must be bound by a cooperative backend')

    def __enter__(self):
        if self._scope is not None or self.forward_closed:
            raise RuntimeError('A weight accumulator owns one forward invocation')
        self._scope = self.compute()
        self._scope.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self._scope.__exit__(*exc)
        finally:
            self._scope = None
            self.close_forward(failed=exc[0] is not None)

    def _task(self):
        gid = torch._C._current_graph_task_id()
        if gid < 0 or torch.is_grad_enabled():
            raise RuntimeError('Weight accumulation requires first-order autograd backward')
        if self.failed:
            raise RuntimeError('Cannot reuse a failed weight accumulator')
        if gid not in self.tasks:
            if self.tasks:
                raise RuntimeError('Concurrent backwards of one accumulator are unsupported')
            task = self.tasks[gid] = _AccumulationTask()

            def cleanup(region=self, task=task):
                pending = region.tasks.pop(gid, None)
                if pending is not None or task.direct:
                    # Direct grads are not autograd edge tensors. Protect them
                    # on the backward caller before it reads/resets .grad.
                    region._join_accumulation(task)
                for hook in task.hooks:
                    hook.remove()
                task.hooks.clear()

            torch.autograd.Variable._execution_engine.queue_callback(cleanup)
        return gid, self.tasks[gid]

    def _parameter_buffer(self, index, task):
        """Use a native leaf's accumulation buffer only for a full backward.

        Tensor hooks and reducer-owned parameters keep ordinary publication.
        The opt-in mode requires serial backward tasks and no custom node hooks.
        """
        from .adapter.reducer import has_reducer_grad_accumulator

        parameter = self.originals[index]
        if (not self.direct_parameter_grads or not isinstance(parameter, torch.nn.Parameter)
                or not parameter.is_leaf or has_reducer_grad_accumulator(parameter)
                or (self.stream is not None and parameter_gradient_stream_name(parameter) != self.stream_name)
                or getattr(parameter, '_backward_hooks', None)
                or getattr(parameter, '_post_accumulate_grad_hooks', None)):
            return None
        node = torch.autograd.graph.get_gradient_edge(parameter).node
        try:
            if not torch._C._will_engine_execute_node(node):
                return None
        except RuntimeError:
            # autograd.grad captures leaf gradients without executing their
            # AccumulateGrad nodes. Preserve its returned-gradient semantics.
            return None
        value = parameter.grad
        witness = None
        if self.stream is not None and self.stream_name == 'default':
            if not task.caller_matches or self.stream != torch.cuda.default_stream(parameter.device):
                return None
            witness = _LeafPublication.observe(node, parameter)
            if witness.stream is None or witness.stream != self.stream or (value is not None and
                    (witness.gradient is None or witness.gradient() is not value)):
                return None
        if value is not None and (not value.is_contiguous() or value.requires_grad
                or value.dtype != get_grad_dtype(parameter) or value.shape != parameter.shape):
            return None
        if value is None:
            value = torch.zeros_like(parameter, dtype=get_grad_dtype(parameter))
            parameter.grad = value
            if witness is not None:
                witness.gradient = weakref.ref(value)
        task.direct.add(index)
        if witness is not None:
            # AccumulateGrad's recorded physical stream is the dW writer.
            # The graph-task callback still joins a different backward caller.
            return value
        producer = self.stream

        def wait_for_writes(gradients, task=task, producer=producer):
            if task.done is not None:
                caller = torch.cuda.current_stream(value.device)
                if caller != producer:
                    caller.wait_event(task.done)
                    value.record_stream(caller)
            return gradients

        task.hooks.append(node.register_prehook(wait_for_writes))
        return value

    def accumulate(self, indices, callback, inputs):
        gid, task = self._task()
        ready = None
        if self.stream is not None:
            producer = torch.cuda.current_stream(self.device)
            if producer != self.stream:
                ready = producer.record_event()
        if self.deferred:
            task.pending.append((indices, callback, inputs, ready))
        else:
            self._accumulate(gid, task, indices, callback, inputs, ready)

    def _accumulate(self, gid, task, indices, callback, inputs, ready):
        try:
            with (
                torch.cuda.stream(self.stream) if self.stream is not None else nullcontext(),
                input_stream_lifetime(inputs, self.stream is not None),
            ):
                for index in indices:
                    if index is not None and index not in task.buffers:
                        parameter = self.originals[index]
                        buffer = self._parameter_buffer(index, task)
                        task.buffers[index] = (buffer if buffer is not None else
                                               torch.zeros_like(parameter, dtype=get_grad_dtype(parameter)))
                # Zeroing private outputs depends only on parameter metadata.
                # It can precede the producer event; callback reads cannot.
                if ready is not None:
                    self.stream.wait_event(ready)
                outputs = tuple(task.buffers.get(index) for index in indices)
                layouts = tuple(
                    ((value.data_ptr(), value.stride(), value.storage_offset()) if value is not None else None)
                    for value in outputs
                )
                returned = tuple(callback(outputs))
                if len(returned) != len(indices):
                    raise RuntimeError('Accumulation callback returned an incorrect gradient count')
                for index, value, expected, layout in zip(indices, returned, outputs, layouts):
                    if index is None:
                        continue
                    parameter = self.originals[index]
                    if (
                        value is not expected
                        or (value.data_ptr(), value.stride(), value.storage_offset()) != layout
                        or value.shape != parameter.shape
                        or value.device != parameter.device
                        or value.dtype != get_grad_dtype(parameter)
                        or value.requires_grad
                    ):
                        raise RuntimeError('Accumulation callback must preserve its supplied gradient buffers')
        except BaseException:
            self.failed = True
            for index in task.direct:
                self.originals[index].grad = None
            for hook in task.hooks:
                hook.remove()
            task.hooks.clear()
            raise
        finally:
            if self.stream is not None:
                task.done = torch.cuda.Event()
                task.done.record(self.stream)
            if self.failed:
                self._join_accumulation(task)
                self.tasks.pop(gid, None)

    def defer(self, indices, callback, inputs):
        def add(outputs):
            gradients = tuple(callback())
            if len(gradients) != len(indices):
                raise RuntimeError('Deferred weight callback returned an incorrect gradient count')
            for index, output, gradient in zip(indices, outputs, gradients):
                if index is None:
                    continue
                if gradient is None or gradient.shape != output.shape or gradient.device != output.device:
                    raise RuntimeError('Deferred weight callback must return each bound gradient')
                output.add_(gradient)
            return outputs

        self.accumulate(indices, add, inputs)

    def _join_accumulation(self, task):
        if task.done is not None:
            caller = torch.cuda.current_stream(self.device)
            if caller != self.stream:
                caller.wait_event(task.done)
                for value in task.buffers.values():
                    value.record_stream(caller)

    def _run_pending(self, gid, task):
        pending, task.pending = task.pending, []
        for indices, callback, inputs, ready in pending:
            self._accumulate(gid, task, indices, callback, inputs, ready)

    def gradients(self, incoming):
        gid = torch._C._current_graph_task_id()
        task = self.tasks.get(gid)
        if task is None:
            return incoming  # E.g. an empty backend retaining ordinary zero grads.
        if task.pending:
            if self.backward_ready is not None and not self.backward_ready.captured:
                raise RuntimeError('The weight backward anchor did not capture async input readiness')
            self._run_pending(gid, task)
        self.tasks.pop(gid, None)
        self._join_accumulation(task)
        result = list(incoming)
        # The GraphTask cleanup still owns task. Hand private buffers to
        # autograd so a leaf with no grad can adopt their storage directly.
        for index in tuple(task.buffers):
            if index not in task.direct:
                value = task.buffers.pop(index)
                result[index] = value if result[index] is None else result[index] + value
        return tuple(result)


def prepare_weight_backward(parameters):
    """Bind cooperative backend parameters inside an accumulation scope."""
    region = getattr(_active, 'compute', None)
    return region.bind(parameters) if region is not None else None
