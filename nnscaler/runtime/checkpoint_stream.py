# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Run checkpoint recomputation without waiting for the incoming gradient.

The original forward's completion event protects unchanged inputs. Replay also
waits for the caller when outer saved-tensor hooks can restore the inputs.
Every backward stream consuming a reconstructed tensor joins the replay.
"""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from threading import local

import torch

from .stream import _get_module_stream, input_stream_lifetime, hold_owners_through_backward, queue_backward_cleanup


_forward_replay_inputs = ContextVar('nnscaler_forward_replay_inputs', default=())


@contextmanager
def forward_replay_scope(inputs):
    """Identify this checkpoint's explicit arguments during replay before backward."""
    token = _forward_replay_inputs.set(inputs)
    try:
        yield
    finally:
        _forward_replay_inputs.reset(token)


def is_forward_replay_input(owner):
    return any(value is owner for value in _forward_replay_inputs.get())


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


def _saved_tensor_hooks():
    top = getattr(torch._C._autograd, '_top_saved_tensors_default_hooks', None)
    if top is None:
        raise RuntimeError('Checkpoint streams require PyTorch saved-tensor hook inspection support')
    return top(False)


class _Forward:
    def __init__(self, state):
        self.state = state
        self.hooks = None

    def __enter__(self):
        self.state.forward_stream = torch.cuda.current_stream(self.state.device)
        hooks = _saved_tensor_hooks()
        if hooks is None:
            raise RuntimeError('Checkpoint stream context must run inside a non-reentrant checkpoint')
        original_pack, original_unpack = hooks
        state = self.state  # Do not retain this context in its own hook closure.

        def unpack(packed):
            gid = torch._C._current_graph_task_id()
            tensor = original_unpack(packed)
            if tensor.device.type == 'cuda':
                state.consume(tensor, gid)
            return tensor

        self.hooks = torch.autograd.graph.saved_tensors_hooks(original_pack, unpack)
        return self.hooks.__enter__()

    def __exit__(self, *exc):
        try:
            return self.hooks.__exit__(*exc)
        finally:
            self.hooks = None
            self.state.ready = torch.cuda.Event()
            self.state.ready.record(self.state.forward_stream)


class _Recompute:
    def __init__(self, state):
        self.state = state
        self.local = local()

    def __enter__(self):
        hooks = _saved_tensor_hooks()
        if hooks is None or self.state.ready is None:
            raise RuntimeError('Recompute stream context must run inside a non-reentrant checkpoint')
        caller = torch.cuda.current_stream(self.state.device)
        stream = _get_module_stream(caller.device, self.state.name)
        stream.wait_event(self.state.ready)
        if self.state.has_outer_hooks:
            # PyTorch unpacks the checkpoint inputs on the caller just before
            # entering this context. It holds them until after the exit join.
            stream.wait_stream(caller)
        original_pack, original_unpack = hooks

        def pack(tensor):
            # Do this before the checkpoint's pack hook, which can raise its
            # intentional early-stop exception after saving the final tensor.
            if tensor.device.type == 'cuda':
                tensor.record_stream(caller)
            return original_pack(tensor)

        stack = ExitStack()
        try:
            stack.enter_context(torch.cuda.stream(stream))
            self.protect_inputs(stack, self.state.dependencies, caller, stream)
            stack.enter_context(torch.autograd.graph.saved_tensors_hooks(pack, original_unpack))
        except BaseException:
            stack.close()
            raise
        if not hasattr(self.local, 'entries'):
            self.local.entries = []
        self.local.entries.append((caller, stream, stack))

    @staticmethod
    def protect_inputs(stack, inputs, caller, stream):
        owners = stack.enter_context(input_stream_lifetime(inputs, True))
        if owners and torch._C._current_graph_task_id() >= 0:
            hold_owners_through_backward(owners, (caller, stream))

    def protect_restored(self, inputs):
        if entries := getattr(self.local, 'entries', None):
            caller, stream, stack = entries[-1]
            self.protect_inputs(stack, inputs, caller, stream)

    def __exit__(self, *exc):
        caller, stream, stack = self.local.entries.pop()
        try:
            return stack.__exit__(*exc)
        finally:
            done = torch.cuda.Event()
            done.record(stream)
            caller.wait_event(done)
            self.state.replayed(torch._C._current_graph_task_id(), done, caller)


class _State:
    def __init__(self, name, dependencies, device):
        self.name, self.dependencies, self.device = name, dependencies, device
        self.has_outer_hooks = _saved_tensor_hooks() is not None
        self.ready = None
        self.forward_stream = None
        self.replays = {}
        self.cleanup_tasks = set()

    def replayed(self, gid, done, caller):
        if gid < 0:
            # A debug unpack replays anew on its invoking stream. __exit__ has joined it.
            return
        self.replays[gid] = (done, caller, {caller.cuda_stream})
        if gid not in self.cleanup_tasks:
            self.cleanup_tasks.add(gid)

            def cleanup():
                self.replays.pop(gid, None)
                self.cleanup_tasks.discard(gid)

            queue_backward_cleanup(cleanup)

    def consume(self, tensor, gid):
        if gid < 0:
            return
        done, first, joined = self.replays[gid]
        caller = torch.cuda.current_stream(tensor.device)
        if caller.cuda_stream not in joined:
            caller.wait_event(done)
            joined.add(caller.cuda_stream)
        if caller != first:
            # Packing already protects the triggering stream. A different
            # consumer also needs allocator protection after its Python
            # backward returns while its CUDA reads are still queued.
            tensor.record_stream(caller)


def contexts(name, inputs, *, backward_ready=None):
    if backward_ready is not None:
        raise ValueError("Checkpoint readiness on a named stream was retired. Use caller-stream "
                         "backward checkpoint prefetch and regenerate the package.")
    return _contexts(name, inputs, inputs)


def _contexts(name, inputs, dependencies):
    devices = {tensor.device for tensor in _tensors(inputs) if tensor.device.type == 'cuda'}
    if not devices:
        return nullcontext(), nullcontext()
    if len(devices) != 1:
        raise ValueError('Checkpoint streams support one CUDA device per region')
    device = next(iter(devices))
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Checkpoint stream contexts do not support CUDA graph capture')
    state = _State(name, dependencies, device)
    return _Forward(state), _Recompute(state)


def run(function, *args, stream, parameters=(), saved_state=False):
    """Keep weights available and protect checkpoint inputs when autograd restores them."""
    forward, replay = _contexts(stream, (*args, *parameters), parameters)

    def invoke(*restored, **kwargs):
        if isinstance(replay, _Recompute):
            replay.protect_restored(restored)
        return function(*restored, **kwargs)

    def context_fn():
        return forward, replay

    if saved_state:
        from .checkpoint_tail import run as rebuild
        return rebuild(invoke, *args, context_fn=context_fn)
    from torch.utils.checkpoint import checkpoint
    return checkpoint(invoke, *args, use_reentrant=False, context_fn=context_fn)
