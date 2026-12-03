# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
from collections import Counter

import pytest
import torch

from nnscaler.runtime.activation_config import CPUOffloadConfig
from nnscaler.runtime.cpu_offloading.transfer import ActivationTransferEngine

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason='CUDA required')


@pytest.mark.parametrize('direction', ['h2d', 'd2h'])
def test_native_dma_selection_submits_whole_storage_once(direction):
    engine = ActivationTransferEngine(CPUOffloadConfig(**{direction + '_backend': 'dma_native'}, copy_chunk_bytes=7),
                                      torch.device('cpu'), Counter())
    src = torch.arange(37, dtype=torch.uint8)
    dst = torch.empty_like(src)
    calls = []
    def copy(destination, source, chunk):
        assert source is src and destination is dst
        calls.append(chunk)
        destination.copy_(source)
        return 6
    engine._native_dma_copy = copy
    engine._copy_into(dst, src, direction)
    assert calls == [7] and torch.equal(dst, src)
    assert engine.stats[direction + '_copy_chunks'] == 6
    assert engine.stats[direction + '_native_dma_batches'] == 1


@cuda
@pytest.mark.parametrize('direction', ['h2d', 'd2h'])
def test_native_dma_keeps_async_allocations_alive(direction):
    from nnscaler.runtime.cpu_offloading.native import copy_dma, prepare_cuda_copy
    prepare_cuda_copy()
    host = torch.full((4096,), 31, dtype=torch.uint8, pin_memory=True)
    gpu = torch.full((4096,), 31, dtype=torch.uint8, device='cuda')
    src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
    dst.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.cuda._sleep(40_000_000)
        assert copy_dma(dst, src, 31) == 133
    del src
    if direction == 'h2d':
        del host
        churn = [torch.full((4096,), 99, dtype=torch.uint8, pin_memory=True) for _ in range(64)]
    else:
        del gpu
        churn = [torch.full((4096,), 99, dtype=torch.uint8, device='cuda') for _ in range(64)]
    stream.synchronize()
    assert torch.all(dst == 31)
    assert len(churn) == 64


@cuda
def test_native_dma_rejects_bad_requests_before_submission():
    from nnscaler.runtime.cpu_offloading.native import copy_dma
    gpu = torch.empty(32, dtype=torch.uint8, device='cuda')
    host = torch.empty(32, dtype=torch.uint8, pin_memory=True)
    with pytest.raises(RuntimeError, match='non-negative'):
        copy_dma(gpu, host, -1)
    with pytest.raises(RuntimeError, match='pinned'):
        copy_dma(gpu, torch.empty(32, dtype=torch.uint8), 1)
    with pytest.raises(RuntimeError, match='sizes'):
        copy_dma(gpu, host[:4], 1)
    with pytest.raises(RuntimeError, match='contiguous'):
        copy_dma(gpu[:16], host[::2], 1)


@cuda
@pytest.mark.parametrize('direction', ['h2d', 'd2h'])
def test_native_dma_keeps_deleted_destination_from_reuse(direction):
    from nnscaler.runtime.cpu_offloading.native import copy_dma, prepare_cuda_copy
    prepare_cuda_copy()
    host = torch.full((4096,), 31, dtype=torch.uint8, pin_memory=True)
    gpu = torch.full((4096,), 31, dtype=torch.uint8, device='cuda')
    src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
    pointer = dst.data_ptr()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.cuda._sleep(40_000_000)
        copy_dma(dst, src, 31)
    del dst
    if direction == 'h2d':
        del gpu
        churn = [torch.full((4096,), 99, dtype=torch.uint8, device='cuda') for _ in range(64)]
    else:
        del host
        churn = [torch.full((4096,), 99, dtype=torch.uint8, pin_memory=True) for _ in range(64)]
    assert all(x.data_ptr() != pointer for x in churn)
    stream.synchronize()
    assert all(torch.all(x == 99) for x in churn)


@cuda
def test_native_batch_validates_later_descriptor_before_any_copy():
    from nnscaler.runtime.cpu_offloading.native import prepare_cuda_copy
    module = prepare_cuda_copy()
    src = torch.ones(4096, dtype=torch.uint8, device='cuda')
    host = torch.zeros(4096, dtype=torch.uint8, pin_memory=True)
    with pytest.raises(RuntimeError, match='sizes'):
        module.copy_dma_batch([host, host[:3]], [src, src], [0, 0], 1024)
    torch.cuda.synchronize()
    assert not host.any()


@cuda
def test_native_restore_batch_preserves_distinct_producer_dependencies():
    from nnscaler.runtime.cpu_offloading.native import NativeDMABatch, prepare_cuda_copy
    submit = prepare_cuda_copy().copy_dma_batch
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    hosts = [torch.empty(4096, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    sources = [torch.full((4096,), n, dtype=torch.uint8, device='cuda') for n in (17, 31)]
    destinations = [torch.empty_like(src) for src in sources]
    dependencies = [torch.cuda.Event() for _ in hosts]
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        for host, src, event in zip(hosts, sources, dependencies):
            torch.cuda._sleep(10_000_000)
            host.copy_(src, non_blocking=True)
            event.record()
    batch = NativeDMABatch(submit, 31)
    for dst, host, event in zip(destinations, hosts, dependencies):
        batch.append(dst, host, event)
    with torch.cuda.stream(consumer):
        assert batch.submit() == 266
    del batch, hosts, sources, dependencies
    consumer.synchronize()
    assert torch.all(destinations[0] == 17) and torch.all(destinations[1] == 31)
