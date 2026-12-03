# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""CUDA transfer dependencies and bounded submission, independent of autograd."""
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import groupby

import torch

from .fence import TransferFence, cuda_event


class ActivationTransferEngine:
    def __init__(self, config, device, stats):
        self.config, self.device, self.stats = config, device, stats
        self.d2h_stream = torch.cuda.Stream(device=device) if device.type == 'cuda' else None
        self.h2d_stream = torch.cuda.Stream(device=device) if device.type == 'cuda' else None
        self.inflight = deque()
        self.inflight_bytes = 0
        self._d2h_batch = ContextVar('activation_d2h_batch', default=False)
        self._h2d_batch = ContextVar('activation_h2d_batch', default=False)
        self._last_restore_wait = None
        self._native_dma_copy = None
        self._native_dma_submit = None
        self._native_batches = {direction: ContextVar('activation_native_' + direction, default=None)
                                for direction in ('d2h', 'h2d')}
        if device.type == 'cuda' and any(v != 'dma' for v in (config.h2d_backend, config.d2h_backend)):
            from .native import copy_dma, prepare_cuda_copy
            self._native_dma_submit = prepare_cuda_copy().copy_dma_batch
            self._native_dma_copy = copy_dma

    @contextmanager
    def _stream_batch(self, stream, active):
        if active.get():
            yield active.get()
            return
        direction = 'd2h' if active is self._d2h_batch else 'h2d'
        native = getattr(self.config, direction + '_backend') == 'dma_native'
        compute_allocations = direction == 'h2d' and self.config.reload_on_compute_stream
        # Native descriptors can be collected while allocations remain on the
        # compute stream. One dependency at submission protects all of them.
        with nullcontext() if native and compute_allocations else torch.cuda.stream(stream):
            fence = TransferFence()
            token = active.set(fence)
            batch_token = None
            batch = None
            if native:
                from .native import NativeDMABatch
                batch = NativeDMABatch(self._native_dma_submit, self.config.copy_chunk_bytes)
                batch_token = self._native_batches[direction].set(batch)
            def publish():
                if fence.used:
                    if batch is not None:
                        try:
                            if compute_allocations:
                                stream.wait_stream(torch.cuda.current_stream(self.device))
                            with torch.cuda.stream(stream):
                                chunks = batch.submit()
                            self.stats[direction + '_native_dma_batches'] += 1
                            self.stats[direction + '_copy_chunks'] += chunks
                            self.stats[direction + '_native_dma_descriptors'] += len(batch.sources)
                        except BaseException as error:
                            # Submission may have failed after some DMA was
                            # queued. Drain only our stream before releasing
                            # descriptors; never publish partial data as valid.
                            fence.fail(error)
                            stream.synchronize()
                            raise
                    fence.publish(stream)
                    self.stats[direction + '_completion_events'] += 1
            try:
                yield fence
            except BaseException:
                # A later allocation can fail after earlier complete DMA calls
                # were enqueued. Publish their fence without draining unrelated
                # queues; individual partial-copy failures drain at the copy site.
                try:
                    publish()
                except BaseException:
                    pass  # Preserve the original error; fence is marked failed.
                raise
            else:
                publish()
            finally:
                if batch_token is not None:
                    self._native_batches[direction].reset(batch_token)
                active.reset(token)

    @contextmanager
    def prefetch_batch(self):
        # Native descriptors batch compute-stream allocations as well. Other
        # backends keep their per-copy stream switching in that allocation mode.
        if self.config.reload_on_compute_stream and self.config.h2d_backend != 'dma_native':
            yield
        else:
            with self._stream_batch(self.h2d_stream, self._h2d_batch):
                yield

    def poll(self):
        """Reap completed copies without waiting for unfinished GPU work."""
        completed = None
        while self.inflight:
            event = self.inflight[0][1]
            if event is not completed and not event.query():
                break
            nbytes, _ = self.inflight.popleft()
            self.inflight_bytes -= nbytes
            completed = event

    def throttle(self, size=0):
        self.poll()
        limit = self.config.max_inflight_bytes
        while self.inflight and self.inflight_bytes + size > limit:
            nbytes, event = self.inflight.popleft()
            event.synchronize()
            self.inflight_bytes -= nbytes
            self.stats['d2h_throttles'] += 1
            self.poll()  # Retire the other storages sharing this batch fence.

    def submit_batch(self, records, producer_events=None):
        """Submit an admitted batch without allocations or host waits between copies."""
        def readiness(record):
            stream = record.producer_stream
            event = record.producer_ready_event or (producer_events or {}).get(stream.cuda_stream)
            return ('event', id(event)) if event is not None else ('stream', stream.cuda_stream)
        # A completion fence must not make earlier ready values depend on a
        # later producer. Keep producer order, sharing a fence only within one
        # contiguous readiness group (including explicit multi-stream saves).
        for _, group in groupby(records, readiness):
            self._submit_ready_batch(list(group), producer_events)

    def _submit_ready_batch(self, records, producer_events=None):
        waited_events, waited_streams = set(), set()
        copied = copied_bytes = 0
        with self._stream_batch(self.d2h_stream, self._d2h_batch):
            for record in records:
                stream = record.producer_stream
                event = record.producer_ready_event or (producer_events or {}).get(stream.cuda_stream)
                # A scope may merge several regions or producing streams. A
                # ready copy must not wait for an unrelated later producer.
                if event is not None:
                    if event not in waited_events:
                        self.d2h_stream.wait_event(cuda_event(event))
                        waited_events.add(event)
                elif stream.cuda_stream not in waited_streams:
                    self.d2h_stream.wait_stream(stream)
                    waited_streams.add(stream.cuda_stream)
                if record.offload():
                    copied += 1
                    copied_bytes += record.size
        if copied:
            self.stats['d2h_committed_groups'] += 1
            self.stats['peak_d2h_batch_bytes'] = max(self.stats['peak_d2h_batch_bytes'], copied_bytes)
            self.stats['peak_queued_d2h_bytes'] = max(
                self.stats['peak_queued_d2h_bytes'], self.inflight_bytes)


    def clear(self):
        """Forget completed bookkeeping after the owner has drained streams."""
        self.inflight.clear()
        self.inflight_bytes = 0
        self._last_restore_wait = None


    def to_host(self, source, destination):
        if not self._d2h_batch.get():
            with self._stream_batch(self.d2h_stream, self._d2h_batch):
                return self.to_host(source, destination)
        try:
            batch = self._native_batches['d2h'].get()
            if batch is not None:
                batch.append(destination, source)
            else:
                source.record_stream(self.d2h_stream)
                self._copy_into(destination, source, 'd2h')
            ready = self._completion(self._d2h_batch, self.d2h_stream, 'd2h')
        except BaseException:
            # A later chunk/event can fail after earlier DMA was enqueued.
            # The caller must not recycle a host buffer without its fence.
            self.d2h_stream.synchronize()
            raise
        self.inflight.append((source.numel() * source.element_size(), ready))
        self.inflight_bytes += source.numel() * source.element_size()
        return ready

    def _completion(self, active, stream, direction):
        fence = active.get()
        if isinstance(fence, TransferFence):
            fence.used = True
            return fence
        # Internal direct-copy calls retain a standalone completion event.
        ready = torch.cuda.Event()
        ready.record(stream)
        self.stats[direction + '_completion_events'] += 1
        return ready


    def _copy_into(self, destination, source, direction):
        """Split transfer submissions without splitting storage ownership or readiness."""
        chunk_bytes = self.config.copy_chunk_bytes
        backend = getattr(self.config, direction + '_backend')
        if backend == 'dma_native':
            if self._native_dma_copy is None:
                raise RuntimeError('Native DMA requires a CUDA transfer engine')
            chunks = self._native_dma_copy(destination, source, chunk_bytes)
            self.stats[direction + '_native_dma_batches'] += int(chunks > 0)
        elif not chunk_bytes or source.numel() * source.element_size() <= chunk_bytes:
            destination.copy_(source, non_blocking=True)
            chunks = int(source.numel() > 0)
        else:
            # The transport operates on flat storage buffers. Never flatten by
            # copying: that would silently allocate a second activation.
            src, dst = source.view(-1), destination.view(-1)
            elements = max(1, chunk_bytes // source.element_size())
            chunks = 0
            for start in range(0, src.numel(), elements):
                dst[start:start + elements].copy_(src[start:start + elements], non_blocking=True)
                chunks += 1
        self.stats[direction + '_copy_chunks'] += chunks

    def wait_for_restore(self, stream, ready):
        previous = self._last_restore_wait
        if (isinstance(ready, TransferFence) and previous is not None
                and previous[0] == stream.cuda_stream and previous[1] is ready):
            self.stats['restore_waits_elided'] += 1
            return
        stream.wait_event(cuda_event(ready))
        self._last_restore_wait = (stream.cuda_stream, ready)

    def to_device(self, source, dependency):
        stream = self.h2d_stream
        destination = None
        if (self.config.reload_on_compute_stream and not self._h2d_batch.get()
                and self.config.h2d_backend != 'dma_native'):
            consumer = torch.cuda.current_stream(self.device)
            destination = torch.empty(source.shape, dtype=source.dtype, device=self.device)
            stream.wait_stream(consumer)
        if self._h2d_batch.get():
            return self._restore_on_stream(source, dependency, destination)
        with self._stream_batch(stream, self._h2d_batch):
            return self._restore_on_stream(source, dependency, destination)

    def _restore_on_stream(self, source, dependency, destination):
        stream = self.h2d_stream
        # Allocation failure has not submitted a read of this host buffer.
        # Propagate it immediately: draining unrelated queued restores can wait
        # on peers that also stopped at OOM. Only partial DMA needs draining.
        if destination is None:
            destination = torch.empty(source.shape, dtype=source.dtype, device=self.device)
        try:
            batch = self._native_batches['h2d'].get()
            if batch is not None:
                batch.append(destination, source, dependency)
            else:
                destination.record_stream(stream)
                stream.wait_event(cuda_event(dependency))
                self._copy_into(destination, source, 'h2d')
            ready = self._completion(self._h2d_batch, stream, 'h2d')
        except BaseException:
            stream.synchronize()
            raise
        return destination, ready
