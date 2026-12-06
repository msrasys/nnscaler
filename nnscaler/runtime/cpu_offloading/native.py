# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Optional native CUDA byte transports; storage ownership stays with the store."""
from functools import lru_cache
from pathlib import Path
import threading

import torch

_build_lock = threading.Lock()


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load
    source = Path(__file__).with_name('csrc')
    return load(
        name='nnscaler_activation_dma',
        sources=[str(source / 'dma.cpp')], with_cuda=True,
        extra_cflags=['-O3', '-Wno-deprecated-declarations'],
        verbose=False,
    )


def prepare_cuda_copy():
    """Build/load once, before entering distributed communication or graph capture."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError('Native activation transfer requires CUDA')
    # lru_cache alone can invoke a builder concurrently on different threads.
    with _build_lock:
        return _extension()


def copy_dma(destination, source, chunk_bytes):
    """Submit ordered DMA commands with one native call, preserving byte boundaries.

    This is deliberately a loop of cudaMemcpyAsync operations, not the CUDA
    unordered batch-copy API. No GPU copy kernels or host waits are introduced.
    """
    chunks = prepare_cuda_copy().copy_dma(destination, source, chunk_bytes)
    torch.autograd.graph.increment_version(destination)
    return chunks


class NativeDMABatch:
    """Collect byte-copy descriptors; issue ordered DMA in one native entry.

    The caller owns stream selection, allocation readiness and completion.
    References here retain both payloads and producer events until submission.
    Reserving the destination version when enqueued lets the store safely
    register a restored value before the batch closes.
    """
    def __init__(self, submit, chunk_bytes):
        self.submit_native = submit
        self.chunk_bytes = chunk_bytes
        self.destinations, self.sources, self.dependencies = [], [], []

    def append(self, destination, source, dependency=None):
        torch.autograd.graph.increment_version(destination)
        self.destinations.append(destination)
        self.sources.append(source)
        self.dependencies.append(dependency)

    def submit(self):
        from .fence import cuda_event

        if not self.sources:
            return 0
        # cuda_event() first enforces publication: CUDA otherwise silently
        # treats a wait on an unrecorded event as already satisfied.
        waits = [cuda_event(event).cuda_event if event is not None else 0
                 for event in self.dependencies]
        return self.submit_native(self.destinations, self.sources, waits, self.chunk_bytes)
