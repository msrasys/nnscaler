#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Saved activation storage with explicit forward scopes and bounded transfers.

The graph selects regions. A scheduler may prefetch a scope by its execution
key; ordinary autograd uses group output hooks. Neither storage identity nor
backward order is inferred from a process-global stack of forward calls.

Saved activations and their storage aliases must remain immutable until their
backward consumers release them. All custom writes must maintain PyTorch's
shared version counter. Raw-pointer/.data writes that bypass that counter and
independently versioned storage aliases are outside this contract. Checks detect
violations at save/transfer/unpack boundaries; they do not intercept writes or
make an invalid program's asynchronous accesses race-free.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import weakref

import torch
from .batch import ActivationBatch, ForwardCommitQueue, ScopeRestoreQueue
from .autograd import SavedActivationContext, _ModuleTensorRef, _TensorOwners
from .schedule import ActivationSchedulePlan, ActivationScheduleCursor
from .store import ActivationStore, _ResidentTensorRef, _SavedTensor


def mark_activation_resident(tensor: torch.Tensor) -> torch.Tensor:
    """Exclude a tensor and all its storage views (e.g. cached MX weights)."""
    tensor.untyped_storage()._nnscaler_activation_resident = True
    return tensor


def activation_offload_pool_stats(module: torch.nn.Module) -> list[dict]:
    """Snapshot each initialized offload pool used by a module tree once.

    Pools are shared across compiled modules. Summing per-module snapshots
    would count that same memory repeatedly. This query never creates a manager
    or a pool; returned dictionaries neither own nor expose runtime resources.
    A shared pool's counters include all its users, even outside this tree.
    """
    pools = {}
    for child in module.modules():
        manager = getattr(child, '_activation_offload_manager', None)
        if manager is not None and manager.pool is not None:
            pools[id(manager.pool)] = manager.pool
    return [pool.snapshot() for pool in pools.values()]


def _iter_tensors(values):
    """Walk nested values without a recursive closure retaining autograd nodes."""
    pending = [values]
    containers = set()
    while pending:
        value = pending.pop()
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, (tuple, list, dict)):
            if id(value) in containers:
                continue
            containers.add(id(value))
            items = tuple(value.values()) if isinstance(value, dict) else value
            pending.extend(reversed(items))


class _OffloadGroup(ActivationBatch):
    def __init__(self, scope):
        # The scope owns its groups for schedule lookahead. A strong reverse
        # link would leak every group's metadata when cyclic GC is disabled.
        super().__init__(scope.manager)
        self._scope = weakref.ref(scope)
        self.manager = scope.manager
        self.keep_resident = scope.keep_resident
        self.transfer = scope.transfer
        self.capture_save_events = scope.commits.capture_save_events
        self.previous = scope.groups[-1] if scope.groups else None
        scope.groups.append(self)

    @property
    def scope(self):
        return self._scope()

    def commit(self):
        if not self.closed:
            self.scope.commits.add(self)

    def backward_entry(self, *unused):
        if not self.manager.config.prefetch_groups:
            return
        if self.transfer is not None:
            # Refill the current logical backward unit after demand consumes
            # prefetch capacity; the queue never rescans already staged values.
            if self.transfer.prefetch():
                scope = self.scope
                if scope is not None and scope.retry_next is not None and scope.retry_next():
                    scope.retry_next = None
            return
        self.prefetch()
        group = self.previous
        remaining = self.manager.config.prefetch_groups
        while group is not None and remaining:
            if group.has_pending_loads():
                group.prefetch()
                remaining -= 1
            group = group.previous

    def watch(self, outputs):
        # Node prehooks execute before the group's backward compute, providing
        # overlap for the previous group without modifying outputs or aliasing.
        seen = set()
        for value in _iter_tensors(outputs):
            if value.grad_fn is not None:
                node = value.grad_fn
                if node not in seen:
                    seen.add(node)
                    node.register_prehook(self.backward_entry)


_scope = ContextVar('nnscaler_activation_offload_scope', default=None)


def mark_retained_scope_tensors(values):
    """Exclude storage already retained by the executor until backward.

    Identities belong to this forward scope, not the tensor or process. The
    executor's saved inputs provide the strong references; this set adds none.
    """
    scope = _scope.get()
    if scope is None or not scope.manager.config.skip_retained_inputs:
        return
    for value in _iter_tensors(values):
        if value.device.type == 'cuda' and value.layout == torch.strided:
            scope.retained_storages.add((value.device, value.untyped_storage()._cdata))


class _ForwardScope:
    def __init__(self, manager, key, immediate_backward, backward_distance, pipeline):
        self.manager = manager
        self.pipeline = pipeline
        self.backward_distance = backward_distance
        self.immediate_backward = immediate_backward
        whole = manager.config.restore_unit(pipeline=pipeline) == 'scope'
        self.resident_reason = None
        if whole and immediate_backward:
            self.resident_reason = 'immediate_backward_resident_bytes'
        elif backward_distance is not None and backward_distance < manager.config.min_offload_gap:
            self.resident_reason = 'short_scope_resident_bytes'
        elif (pipeline and manager.config.skip_first_microbatches and isinstance(key, tuple) and len(key) == 2
              and isinstance(key[1], int) and 0 <= key[1] < manager.config.skip_first_microbatches):
            self.resident_reason = 'initial_microbatch_resident_bytes'
        self.keep_resident = self.resident_reason is not None
        self.retry_next = None
        self.transfer = ScopeRestoreQueue(manager) if whole else None
        self.commits = ForwardCommitQueue(manager, unit=manager.config.commit_unit(pipeline=pipeline),
                                          target_bytes=manager.config.commit_batch_bytes)
        self.complete = False
        self.groups = []
        self._entry_groups = None
        self.retained_storages = set()
        self.retained_saved = set()

    def prefetch(self):
        if self.transfer is not None:
            return self.transfer.prefetch(from_schedule=True)
        # Shape-only ops, filtered tensors and checkpoint tails can create
        # empty regions. They must not hide the actual backward entry group.
        groups = self._entry_groups
        if groups is None:
            groups = []
            selected_records = set()
            remaining = self.manager.config.scope_prefetch_groups
            for group in reversed(self.groups):
                if not remaining:
                    break
                pending = {record.uid for ref in group.records if (record := ref()) is not None
                           and record.d2h_event is not None and record.device_tensor is None}
                if pending - selected_records:
                    groups.append(group)
                    selected_records.update(pending)
                    remaining -= 1
            if self.complete:
                # Retries refill this backward-entry window. They must not
                # silently advance it to more groups on every action hint.
                self._entry_groups = groups
        blocked = False
        for group in groups:
            group.prefetch(from_schedule=True)
            blocked |= any((record := ref()) is not None
                           and record.d2h_event is not None and record.device_tensor is None
                           and record.size <= self.manager.config.max_prefetch_bytes
                           for ref in group.records)
        return not blocked

    def finish_forward(self):
        self.commits.submit()
        if self.transfer is not None:
            self.transfer.seal(self.groups)
        self.complete = True

    def abort(self):
        self.commits.abort()
        if self.transfer is not None:
            self.transfer.abort()


class ActivationOffloadManager(ActivationStore):
    def __init__(self, module, config):
        super().__init__(config)
        self.owners = _TensorOwners((*module.parameters(), *module.buffers()))
        self.scopes = {}

    @contextmanager
    def scope(self, key=None, immediate_backward=False, backward_distance=None, pipeline=False):
        current = _scope.get()
        if key is None and current is not None and current.manager is self:
            yield current
            return
        scope = _ForwardScope(self, key, immediate_backward, backward_distance, pipeline)
        if key is not None:
            if key in self.scopes:
                raise RuntimeError(f'Duplicate activation forward scope: {key}')
            self.scopes[key] = scope
        token = _scope.set(scope)
        try:
            yield scope
            scope.finish_forward()
        except BaseException:
            scope.abort()
            self.scopes.pop(key, None)
            raise
        finally:
            _scope.reset(token)

    def prefetch(self, key):
        scope = self.scopes.get(key)
        if scope is not None and self.config.prefetch_groups:
            self.pool.stats['schedule_prefetch_calls'] += 1
            return scope.prefetch()
        return True

    @contextmanager
    def schedule(self, entries, *, backward_positions=None):
        plan = ActivationSchedulePlan(entries, backward_positions=backward_positions)
        steps = self.config.pipeline_prefetch_steps if self.config.prefetch_groups else 0
        def request(key, lead):
            # A request at the consuming backward has no intervening compute action.
            # Account only bytes that the store actually submits during this request.
            token = self._prefetch_ahead.set(lead > 0)
            try:
                return self.prefetch(key)
            finally:
                self._prefetch_ahead.reset(token)

        def defer(key, retry):
            scope = self.scopes.get(key)
            if scope is not None and scope.transfer is not None:
                scope.retry_next = retry

        cursor = ActivationScheduleCursor(plan, steps, request, trigger=self.config.prefetch_trigger, defer=defer)
        try:
            yield cursor
        finally:
            for use in plan.uses:
                scope = self.scopes.pop(use.key, None)
                if scope is not None:
                    scope.abort()

    def finish(self, key):
        self.scopes.pop(key, None)

    def pack(self, tensor, group):
        if tensor.device.type != 'cuda' or tensor.layout != torch.strided:
            return self._resident(tensor, 'host_or_unsupported_layout')
        if tensor.device != self.device:
            raise ValueError(f'CPU offloading only supports one CUDA device per module: {self.device}')
        value = self.owners.pack(tensor)
        if value is not None:
            return value
        storage = tensor.untyped_storage()
        identity = (tensor.device, storage._cdata)
        if identity in group.scope.retained_storages:
            key = (*identity, tensor._version)
            if key not in group.scope.retained_saved:
                group.scope.retained_saved.add(key)
                self.pool.stats['retained_input_bytes'] += storage.nbytes()
                self.pool.stats['retained_input_storages'] += 1
            return self._resident(tensor, 'executor_retained_input')
        reason = self.residency_reason(tensor)
        if reason is not None:
            return self._resident(tensor, reason)
        size = storage.nbytes()
        if (self.config.min_offload_size_gap_bytes
                and (distance := group.scope.backward_distance) is not None
                and size * distance < self.config.min_offload_size_gap_bytes):
            # Use storage size so ordinary views within one scope make the
            # same decision. Keep SavedVariable's version check on this path.
            seen = getattr(group.scope, '_size_gap_saved', None)
            if seen is None:
                seen = group.scope._size_gap_saved = set()
            saved_key = (*identity, tensor._version)
            if saved_key not in seen:
                seen.add(saved_key)
                self.pool.stats['size_gap_resident_bytes'] += size
                self.pool.stats['size_gap_resident_storages'] += 1
            return self._resident(tensor, 'below_size_gap')
        return self._capture(tensor, group, admitted=True)


class _NoGradRegion:
    @staticmethod
    def checkpoint(function, *args, use_reentrant=False, **kwargs):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(function, *args, use_reentrant=use_reentrant, **kwargs)

    @staticmethod
    def watch(outputs):
        pass


no_grad_region = nullcontext(_NoGradRegion())


class CPUOffloadContext(SavedActivationContext):
    """Collect saved tensors and submit D2H together at the region boundary.

    With non-reentrant checkpointing this context wraps the checkpoint *call*,
    so only checkpoint inputs are saved here. Replayed intermediates remain on
    the GPU. Call ``watch(outputs)`` to install backward group lookahead hooks.
    """
    def __init__(self, module, *, tail=False):
        self.manager = module._get_activation_offload_manager()
        super().__init__(self.manager)
        self.tail = tail

    def _forward_context(self):
        return self.manager.scope()

    def _make_group(self, scope):
        return _OffloadGroup(scope)

    def _finish_forward(self, exc_type):
        if exc_type is None:
            self.group.commit()
        else:
            self.group.abort()

    def _pack(self, tensor):
        if self.group.scope.keep_resident or (self.tail and self.group.scope.immediate_backward):
            value = self.manager.owners.pack(tensor)
            if value is not None:
                return value
            label = (self.group.scope.resident_reason if self.group.scope.keep_resident
                     else 'immediate_backward_resident_bytes')
            self.manager.pool.stats[label] += tensor.numel() * tensor.element_size()
            return self.manager._resident(tensor, label)
        return self.manager.pack(tensor, self.group)

    def _unpack(self, value):
        if isinstance(value, _SavedTensor):
            # Correctness fallback for disconnected outputs or branched graphs.
            # The explicit scheduler and group hooks normally prefetch earlier.
            tensor = value.unpack()
            self.group.backward_entry()
            return tensor
        if isinstance(value, (_ModuleTensorRef, _ResidentTensorRef)):
            return value.unpack()
        return value

    def watch(self, outputs):
        if not self.group.keep_resident:
            self.group.watch(outputs)
