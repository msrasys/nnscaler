# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Eager checkpoint replay at an independent operation's launch boundary.

Uses the installed non-reentrant checkpoint hook contract. No work is
borrowed from another forward invocation. GPU users join a forward prefetch at
the end of its segment, and all cached values retain normal allocator tracking.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import local, Lock, RLock
import weakref

import torch
import torch.utils.checkpoint as ckpt
from torch.multiprocessing.reductions import StorageWeakRef

from .backward import BackwardLaunchPoint
from .checkpoint_stream import forward_replay_scope
from .stream import input_stream_lifetime, hold_owners_through_backward, wait_on_other_stream

_budgets = {}
_budgets_lock = RLock()


def require_prefetch_hook_inspection():
    inspect_hooks = getattr(torch._C._autograd, '_top_saved_tensors_default_hooks', None)
    if not callable(inspect_hooks):
        raise RuntimeError('Checkpoint prefetch requires saved-tensor hook inspection '
                           '(upstream PyTorch 2.8+). Remove the prefetch rule to replay on demand.')
    return inspect_hooks


def device_budget(device, limit):
    with _budgets_lock:
        if device not in _budgets:
            _budgets[device] = _ReservationPool()
        return Budget(limit, _budgets[device])


def tensors(values):
    pending, seen = [values], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            yield value
        elif type(value) is dict:
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)


def frame_from_hook(hook):
    for cell in getattr(hook, '__closure__', None) or ():
        value = cell.cell_contents
        if isinstance(value, ckpt._CheckpointFrame):
            return value
    raise RuntimeError('Prefetch requires the installed non-reentrant checkpoint hook')


class _ReservationPool:
    """Bytes outstanding on one device, including GPU consumers still in flight."""
    def __init__(self):
        self.used = self.peak = 0
        self.pending = []
        self.lock = RLock()

    def poll(self, wait=False):
        with self.lock:
            remaining = []
            for event, size in self.pending:
                if wait:
                    event.synchronize()
                if wait or event.query():
                    self.used -= size
                else:
                    remaining.append((event, size))
            self.pending = remaining


@dataclass(frozen=True)
class Budget:
    """An invocation's fixed admission limit against the shared device pool."""
    limit: int
    pool: _ReservationPool = field(default_factory=_ReservationPool)

    @property
    def used(self):
        return self.pool.used

    @property
    def peak(self):
        return self.pool.peak

    def poll(self, wait=False):
        self.pool.poll(wait)

    def reserve(self, size):
        pool = self.pool
        with pool.lock:
            pool.poll()
            if pool.used + size > self.limit:
                return None
            pool.used += size
            pool.peak = max(pool.peak, pool.used)
            return Lease(pool, size)


class Lease:
    def __init__(self, pool, size):
        self.pool, self.size, self.event = pool, size, None
        self.finalizer = None

    def shrink(self, size):
        with self.pool.lock:
            if not 0 <= size <= self.size:
                raise RuntimeError('Checkpoint replay grew its saved storage footprint; prefetch budget cannot be honored')
            self.pool.used -= self.size - size
            self.size = size

    def release(self, event=None):
        with self.pool.lock:
            if self.finalizer is not None:
                self.finalizer.detach()
                self.finalizer = None
            if not self.size:
                return
            event = event or self.event
            if event is None:
                self.pool.used -= self.size
            else:
                self.pool.pending.append((event, self.size))
            self.size = 0

    def __del__(self):
        self.release()


class Prefetch(BackwardLaunchPoint):
    def __init__(self, stream, budget):
        super().__init__(())
        if stream != 'default':
            raise ValueError("Checkpoint prefetch now runs on the caller. Set stream='default' and regenerate the package.")
        self.name, self.budget = stream, budget
        self.frame_ref = None
        self.token = object()
        self.prefetched = False
        self.cuda = False
        self.forward_done = self.done = self.done_stream = self.lease = None
        self.replaying = False
        self.gids = set()
        self.validated_gids = set()
        self.active_leases = {}
        self.joined = set()
        self.caller_replay_gid = None
        self.consumer_hook = None
        self.opaque = []
        self.stats = dict(launched=0, budget_skips=0, reused=0, estimated_bytes=0, retained_bytes=0, consumer_releases=0)
        self.supported = True
        self.lock = Lock()
        self.replay_inputs = ()
        self.input_versions = ()

    def __exit__(self, exc_type, exc_value, traceback):
        super().__exit__(exc_type, exc_value, traceback)
        if exc_type is None and not self.captured:
            raise RuntimeError('The checkpoint prefetch backend did not capture its launch point')

    def contexts(self, inputs):
        if self.frame_ref is not None:
            raise RuntimeError('A checkpoint prefetch point belongs to one forward invocation')
        inspect_hooks = require_prefetch_hook_inspection()
        hooks = inspect_hooks(False)
        if hooks is not None:
            try:
                parent = frame_from_hook(hooks[0])
            except RuntimeError:
                parent = None
            if parent is not None:
                raise RuntimeError('Checkpoint prefetch does not support nested checkpoints')
        devices = {value.device for value in tensors(inputs) if value.is_cuda}
        if len(devices) > 1:
            raise ValueError('Prefetch requires one device')
        self.device = next(iter(devices)) if devices else torch.device('cpu')
        self.cuda = self.device.type == 'cuda'
        self.has_outer_hooks = hooks is not None
        if self.cuda:
            operands = inputs if isinstance(inputs, (tuple, list)) else (inputs,)
            self.input_owner_ids = {id(value) for value in operands if not isinstance(value, torch.Tensor)}
        if isinstance(self.budget, int):
            self.budget = device_budget(self.device, self.budget)
        if self.cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Checkpoint prefetch requires eager execution')
        return self.forward_context(inputs), Reusable(self.recompute_context)

    def record_ready(self):
        if self.cuda:
            super().record_ready()
        else:
            self.ready = True

    @contextmanager
    def forward_context(self, inputs):
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
        if hooks is None:
            raise RuntimeError('Missing checkpoint hooks')
        pack, unpack = hooks
        frame = frame_from_hook(pack)
        self.frame_ref = weakref.ref(frame)
        self.estimate = 0
        input_storage = {}
        saved_storage = {}
        for value in tensors(inputs):
            try:
                storage = value.untyped_storage()
                input_storage[storage._cdata] = StorageWeakRef(storage)
            except (RuntimeError, NotImplementedError):
                self.supported = False
        self.input_storage = input_storage
        self.forward_stream = torch.cuda.current_stream(self.device) if self.cuda else None

        def capture(value):
            # Weak storage references preserve identity without pinning GPU
            # allocations. Pointer reuse during the original forward must not
            # cause distinct activations to be mistaken for one allocation.
            try:
                storage = value.untyped_storage()
                if value.device == self.device:
                    key = storage._cdata
                    if key in input_storage:
                        # Outer hooks can restore aliased arguments as independent buffers.
                        if self.has_outer_hooks:
                            self.estimate += storage.nbytes()
                    elif key not in saved_storage:
                        saved_storage[key] = StorageWeakRef(storage)
                        self.estimate += storage.nbytes()
            except (RuntimeError, NotImplementedError):
                self.supported = False
            return pack(value)

        def consume(holder):
            if torch._C._current_graph_task_id() < 0:
                return unpack(holder)  # Ordinary debug inspection outside backward.
            gid = self.graph_id()
            if torch.is_grad_enabled():
                if self.prefetched:
                    self.clear(frame, self.token)
                    self.prefetched = False
                    self.lease.release(self.done)
                    self.lease = None
                raise RuntimeError('Checkpoint prefetch supports first-order gradients only')
            if self.gids and gid not in self.gids:
                raise RuntimeError('Concurrent backward of one prefetched checkpoint is unsupported')
            if (self.prefetched or gid in self.gids) and gid not in self.validated_gids:
                try:
                    self.validate_input_versions()
                    # Ordinary checkpoint replay checks these versions at its
                    # first backward unpack. Prefetch ran earlier, so retain
                    # that check when its cache is actually consumed.
                    if not self.has_outer_hooks:
                        frame.input_saver.grad_fn.saved_tensors
                except BaseException:
                    key = self.token if self.prefetched else gid
                    self.clear(frame, key)
                    if self.prefetched:
                        lease, self.lease = self.lease, None
                        self.prefetched = False
                    else:
                        lease = self.active_leases.pop(gid, None)
                        self.gids.discard(gid)
                    if lease is not None:
                        lease.release(self.done)
                    raise
            if self.prefetched:
                self.adopt(gid)
            if gid in self.gids:
                if self.cuda:
                    caller = torch.cuda.current_stream(self.device)
                    if (gid, caller) not in self.joined:
                        wait_on_other_stream(caller, self.done, self.done_stream)
                        self.joined.add((gid, caller))
                value = unpack(holder)
                if gid not in self.validated_gids:
                    self.validated_gids.add(gid)
                    self.stats['reused'] += 1
                if self.cuda and value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(self.device))
                if self.caller_replay_gid == gid and not frame.recomputed[gid] and len(self.joined) <= 1:
                    self.release_after_consumer(gid)
                return value
            return unpack(holder)

        with torch.autograd.graph.saved_tensors_hooks(capture, consume):
            yield
        saved_storage.clear()
        self.stats['estimated_bytes'] = self.estimate
        if self.cuda:
            self.forward_done = torch.cuda.Event()
            self.forward_done.record(self.forward_stream)
        self.input_versions = tuple((weakref.ref(value), value._version) for value in tensors(inputs))

    @staticmethod
    def graph_id():
        group_type = getattr(ckpt, 'GraphExecGroup', None)
        group = group_type._get_current_group() if group_type is not None else None
        if group is not None:
            raise RuntimeError('Checkpoint prefetch does not support GraphExecGroup')
        return torch._C._current_graph_task_id()

    @contextmanager
    def recompute_context(self):
        if not self.cuda or not self.replaying:
            yield
            return
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
        pack, unpack = hooks
        caller = torch.cuda.current_stream(self.device)
        wait_on_other_stream(caller, self.forward_done, self.forward_stream)
        if self.replaying and self.ready is not None:
            wait_on_other_stream(caller, self.ready, self.ready_stream)

        def tracked(value):
            if value.is_cuda:
                value.record_stream(caller)
            return pack(value)

        # Replay reads the tensors restored by the checkpoint's input saver.
        # It may also use closed-over parameters supplied to contexts().
        dependencies = tuple(value for ref, _ in self.input_versions if (value := ref()) is not None)
        with torch.cuda.stream(caller), input_stream_lifetime((self.replay_inputs, dependencies), True) as owners:
            if torch._C._current_graph_task_id() >= 0:
                hold_owners_through_backward(owners, (caller,))
            else:
                self.opaque.extend(owners)
            try:
                with torch.autograd.graph.saved_tensors_hooks(tracked, unpack):
                    yield
            finally:
                event = torch.cuda.Event()
                event.record(caller)
                self.done, self.done_stream = event, caller

    def prefetch(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Concurrent replay of one checkpoint is unsupported')
        try:
            return self._prefetch()
        finally:
            self.lock.release()

    def validate_input_versions(self):
        if any(value._version != version for ref, version in self.input_versions if (value := ref()) is not None):
            raise RuntimeError('Checkpoint inputs were modified by an inplace operation before replay')

    def _prefetch(self):
        frame = self.frame_ref() if self.frame_ref is not None else None
        if frame is None or not frame.weak_holders or self.prefetched or not self.supported:
            return False
        if not frame.forward_completed:
            raise RuntimeError('Cannot prefetch an incomplete checkpoint forward')
        gid = self.graph_id()
        backward = gid != -1
        if backward and torch.is_grad_enabled():
            raise RuntimeError('Checkpoint prefetch supports first-order gradients only')
        if self.gids and gid not in self.gids:
            raise RuntimeError('Concurrent backward of one prefetched checkpoint is unsupported')
        if backward and frame.is_recomputed[gid]:
            return False
        key = gid if backward else self.token
        lease = self.budget.reserve(self.estimate)
        if lease is None:
            self.stats['budget_skips'] += 1
            return False
        # The cache belongs to the checkpoint frame, even when a caller keeps
        # the launch point itself for inspection after abandoning the graph.
        lease.finalizer = weakref.finalize(frame, lease.release)
        lease.finalizer.atexit = False
        self.lease = lease
        self.replaying = True
        self.done = self.done_stream = None
        if self.cuda and not backward:
            self.ready_stream = torch.cuda.current_stream(self.device)
            self.ready = self.ready_stream.record_event()
        try:
            self.validate_input_versions()
            ctx = frame.input_saver.grad_fn
            args = ctx.get_args(ctx.saved_tensors)
            if self.cuda:
                # The input saver also carries compiler-only objects (e.g. dW
                # regions), which own their buffers and require no stream hold.
                self.replay_inputs = tuple(v for v in args if isinstance(v, torch.Tensor)
                                           or type(v) in (dict, list, tuple) or id(v) in self.input_owner_ids)
            try:
                with ckpt._recomputation_hook(weakref.ref(frame), key), torch.enable_grad():
                    run = getattr(ckpt, '_run_fn_with_dynamo_disabled', lambda fn, *args: fn(*args))
                    if backward:
                        run(frame.recompute_fn, *args)
                    else:
                        with forward_replay_scope(args):
                            run(frame.recompute_fn, *args)
            except ckpt._StopRecomputationError:
                pass
            frame.is_recomputed[key] = True
            frame.check_recomputed_tensors_match(key)
            storages = {}
            for value in frame.recomputed[key].values():
                storage = value.untyped_storage()
                if value.device == self.device and storage._cdata not in self.input_storage:
                    storages[storage._cdata] = storage.nbytes()
            actual_bytes = sum(storages.values())
            if self.has_outer_hooks and actual_bytes > lease.size:
                # A hook may unpack a view of a much larger allocation. Drop
                # this speculative state; the ordinary checkpoint can replay it.
                self.clear(frame, key)
                lease.release(self.done)
                self.lease = None
                self.opaque.clear()
                self.stats['budget_skips'] += 1
                return False
            lease.shrink(actual_bytes)
            self.stats['retained_bytes'] = actual_bytes
            lease.event = self.done
            self.stats['launched'] += 1
            if backward:
                self.attach_cleanup(gid)
                self.caller_replay_gid = gid
            else:
                self.prefetched = True
        except BaseException:
            self.clear(frame, key)
            if self.cuda and self.done is not None:
                wait_on_other_stream(torch.cuda.current_stream(self.device), self.done, self.done_stream)
            lease.release(self.done)
            self.lease = None
            self.opaque.clear()
            raise
        finally:
            self.replay_inputs = ()
            self.replaying = False
        return True

    def submitted(self):
        if not self.captured or self.ready is None:
            raise RuntimeError('The checkpoint prefetch backend did not record its input readiness')
        self.prefetch()

    def adopt(self, gid):
        if gid == -1:
            raise RuntimeError('Prefetched tensors must be consumed by backward')
        frame = self.frame_ref()
        if frame.is_recomputed[gid]:
            raise RuntimeError('Checkpoint was recomputed before adopting its prefetch')
        frame.recomputed[gid] = frame.recomputed.pop(self.token)
        frame.recomp_counter[gid] = frame.recomp_counter.pop(self.token)
        frame.is_recomputed[gid] = frame.is_recomputed.pop(self.token)
        for ref in frame.weak_holders:
            holder = ref()
            if holder is not None and self.token in holder.handles:
                holder.handles[gid] = holder.handles.pop(self.token)
        self.prefetched = False
        self.attach_cleanup(gid)

    def attach_cleanup(self, gid):
        self.gids.add(gid)
        lease = self.lease
        self.lease = None
        # A GPU consumer can outlive the checkpoint frame. Keep the reservation
        # until its last same-stream consumer or, for other paths, the GraphTask.
        if lease.finalizer is not None:
            lease.finalizer.detach()
            lease.finalizer = None
        self.active_leases[gid] = lease
        stream = torch.cuda.current_stream(self.device) if self.cuda else None
        if self.cuda:
            hold_owners_through_backward(self.opaque, (stream,))
        self.opaque.clear()

        def cleanup():
            if self.consumer_hook is not None:
                self.consumer_hook.remove()
                self.consumer_hook = None
            self.caller_replay_gid = None
            lease = self.active_leases.pop(gid, None)
            frame = self.frame_ref()
            if frame is not None:
                self.clear(frame, gid)
            event = None
            if lease is not None and self.cuda:
                # The engine need not join consumer streams on an aborted task.
                # Fence each stream on which cached values were handed out.
                wait_on_other_stream(stream, self.done, self.done_stream)
                for task, consumer in self.joined:
                    if task == gid and consumer != stream:
                        stream.wait_event(consumer.record_event())
                event = stream.record_event()
            if lease is not None:
                lease.release(event)
            self.gids.discard(gid)
            self.validated_gids.discard(gid)
            self.joined = {key for key in self.joined if key[0] != gid}

        # The engine drops queued callbacks if a backward node raises. Run the
        # same idempotent cleanup when the engine drops its callback, so a
        # retained checkpoint can retry and its reservation cannot leak.
        def on_graph_end():
            finalize()

        finalize = weakref.finalize(on_graph_end, cleanup)
        finalize.atexit = False
        torch.autograd.Variable._execution_engine.queue_callback(on_graph_end)

    def release_after_consumer(self, gid):
        # Native checkpoint unpack dropped the last cached holder. The current
        # node has the value but has not yet enqueued the kernels that read it.
        self.caller_replay_gid = None
        node = torch._C._current_autograd_node()
        if node is None:
            return
        stream = torch.cuda.current_stream(self.device) if self.cuda else None

        def consumed(*_):
            self.consumer_hook.remove()
            self.consumer_hook = None
            lease = self.active_leases.pop(gid)
            lease.release(stream.record_event() if stream is not None else None)
            self.stats['consumer_releases'] += 1

        self.consumer_hook = node.register_hook(consumed)

    @staticmethod
    def clear(frame, gid):
        frame.recomputed.pop(gid, None)
        frame.recomp_counter.pop(gid, None)
        frame.is_recomputed.pop(gid, None)
        for ref in frame.weak_holders:
            holder = ref()
            if holder is not None:
                holder.handles.pop(gid, None)

    def finish_forward(self):
        if self.cuda and self.done is not None:
            wait_on_other_stream(torch.cuda.current_stream(self.device), self.done, self.done_stream)


class Reusable:
    def __init__(self, factory):
        self.factory, self.local = factory, local()

    def __enter__(self):
        if not hasattr(self.local, 'stack'):
            self.local.stack = []
        context = self.factory()
        result = context.__enter__()
        self.local.stack.append(context)
        return result

    def __exit__(self, *exc):
        return self.local.stack.pop().__exit__(*exc)


@contextmanager
def prefetch_scopes():
    """Join this forward invocation's prefetched work, including exception exits."""
    points = []
    try:
        yield points
    finally:
        for point in points:
            point.finish_forward()
