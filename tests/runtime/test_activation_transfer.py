"""Byte transfers, producer dependencies, and partial submission failures."""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from nnscaler.runtime.activation_config import CPUOffloadConfig
from nnscaler.runtime.cpu_offloading.transfer import ActivationTransferEngine


@pytest.mark.parametrize('chunk', [0, 1, 7, 64])
@pytest.mark.parametrize('direction', ['d2h', 'h2d'])
def test_chunked_copy_preserves_offsets_contents_and_storage(chunk, direction):
    engine = ActivationTransferEngine(CPUOffloadConfig(copy_chunk_bytes=chunk),
                                      torch.device('cpu'), Counter())
    source = torch.arange(37, dtype=torch.uint8)
    backing = torch.full((49,), 255, dtype=torch.uint8)
    destination = backing[5:42]
    storage = backing.untyped_storage()
    engine._copy_into(destination, source, direction)
    assert destination.untyped_storage() is storage
    assert torch.equal(destination, source)
    assert torch.equal(backing[:5], torch.full((5,),255,dtype=torch.uint8))
    assert torch.equal(backing[42:], torch.full((7,),255,dtype=torch.uint8))
    count = (37+chunk-1)//chunk if chunk else 1
    assert engine.stats[direction+'_copy_chunks'] == count


class Stream:
    cuda_stream = 17
    def __init__(self):
        self.time = 0
        self.waits = 0
        self.syncs = 0
    def wait_event(self, ready):
        self.time = max(self.time, ready.time)
        self.waits += 1
    def synchronize(self):
        self.syncs += 1


def test_batch_uses_each_record_producer_and_reports_physical_bytes(monkeypatch):
    engine = ActivationTransferEngine(CPUOffloadConfig(), torch.device('cpu'), Counter())
    joined = []
    engine.d2h_stream = SimpleNamespace(wait_event=joined.append, wait_stream=joined.append)
    monkeypatch.setattr(engine, '_stream_batch', lambda *args: nullcontext())
    first, later = object(), object()
    source_stream = SimpleNamespace(cuda_stream=1)
    records = [SimpleNamespace(size=4,producer_stream=source_stream,producer_ready_event=event,
                               offload=lambda: True) for event in (first,later)]
    engine.submit_batch(records, {1:later})
    assert joined == [first,later]
    assert engine.stats['peak_d2h_batch_bytes'] == 4
    assert engine.stats['d2h_committed_groups'] == 2


@pytest.mark.parametrize('direction', ['d2h','h2d'])
def test_copy_submission_failure_drains_queued_work_before_buffer_reuse(monkeypatch, direction):
    engine = ActivationTransferEngine(CPUOffloadConfig(copy_chunk_bytes=4),
                                      torch.device('cpu'), Counter())
    stream = Stream()
    engine.d2h_stream = engine.h2d_stream = stream
    source, destination = torch.ones(8,dtype=torch.uint8), torch.zeros(8,dtype=torch.uint8)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *args: None)
    def fail_copy(dst, src, direction):
        dst[:4].copy_(src[:4])
        raise RuntimeError('second chunk failed')
    monkeypatch.setattr(engine, '_copy_into', fail_copy)
    with pytest.raises(RuntimeError, match='second chunk failed'):
        if direction == 'd2h':
            token = engine._d2h_batch.set(True)
            try:
                engine.to_host(source, destination)
            finally:
                engine._d2h_batch.reset(token)
        else:
            engine._restore_on_stream(source, SimpleNamespace(time=0), destination)
    assert torch.equal(destination[:4], source[:4]) and stream.syncs == 1
    assert not engine.inflight and engine.inflight_bytes == 0


@pytest.mark.parametrize('chunk', [0,4])
def test_restore_allocation_failure_does_not_wait_on_unrelated_transfers(monkeypatch,chunk):
    engine = ActivationTransferEngine(CPUOffloadConfig(copy_chunk_bytes=chunk),
                                      torch.device('cpu'), Counter())
    stream = Stream()
    engine.h2d_stream = stream
    source = torch.ones(8,dtype=torch.uint8)
    def fail_allocation(*args,**kwargs):
        raise torch.OutOfMemoryError('destination allocation failed')
    monkeypatch.setattr(torch,'empty',fail_allocation)
    with pytest.raises(torch.OutOfMemoryError,match='destination allocation failed'):
        engine._restore_on_stream(source,SimpleNamespace(time=100),None)
    assert stream.syncs == stream.waits == 0
