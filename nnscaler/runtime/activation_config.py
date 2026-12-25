# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Configuration shared by activation storage and its scheduling adapters."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CPUOffloadConfig:
    # Rounded pinned block capacity, shared across this process's modules.
    max_cpu_bytes: int = 8 * 1024**3
    min_tensor_bytes: int = 1024**2
    max_inflight_bytes: int = 512 * 1024**2
    max_prefetch_bytes: int = 512 * 1024**2
    prefetch_groups: int = 1
    scope_prefetch_groups: int = 1
    reload_on_compute_stream: bool = True
    skip_retained_inputs: bool = True
    min_offload_gap: int = 0
    # Minimum backing-storage bytes * scheduled local F/B action distance.
    # Zero disables this size-aware lifetime filter; unknown distances retain
    # the existing behavior (ordinary non-pipeline autograd has no schedule).
    min_offload_size_gap_bytes: int = 0
    # Snapshot producer readiness at saved-tensor capture. Group commit can
    # then overlap D2H with later compute that only reads immutable inputs.
    # Custom asynchronous producers must join the saving stream before save;
    # this option cannot infer producer completion from a tensor's allocation.
    use_save_events: bool = False
    # Leave headroom for the dataloader, optimizer, compilation and other ranks.
    host_reserve_bytes: int = 32 * 1024**3
    # Keep disproportionate views resident; 0 permits copying their full storage.
    max_storage_to_tensor_ratio: int = 8
    # Restore coverage: auto uses scheduled F/B scopes, groups otherwise.
    transfer_unit: str = 'auto'
    # Forward submission is independent of restore coverage. auto preserves
    # the historical transfer_unit choice; group starts D2H inside a forward.
    # checkpoint additionally submits checkpoint inputs before its compute.
    forward_commit_unit: str = 'auto'
    # Target bytes per physical D2H batch. Scope submissions also flush at a
    # closed region once accumulated bytes reach this target. Zero disables
    # subdivision/early flush. One indivisible storage may exceed the target.
    commit_batch_bytes: int = 0
    # Maximum bytes per transfer call/kernel (0: one call per storage). Chunking preserves
    # whole-storage ownership/aliasing; it does not cap a tensor's allocation.
    copy_chunk_bytes: int = 0
    # Local virtual-stage F/B actions before the consuming backward. Zero
    # disables cross-action lookahead; group/current-backward refill remains.
    pipeline_prefetch_steps: int = 1
    # Version 4 marks only surviving executor input-gradient boundaries as resident.
    _schedule_version: int = 4
    # Which pipeline actions may issue cross-scope H2D prefetch requests.
    # Backward-only avoids launching them during forward CPU rendezvous; the
    # first backward still loads its own scope correctly when no lead exists.
    prefetch_trigger: str = 'all'
    # Optional CUDA transfer implementations, selected independently by direction.
    h2d_backend: str = 'dma'
    d2h_backend: str = 'dma'

    # Target H2D bytes per completion fence inside a logical restore scope.
    # Zero publishes the whole admitted prefix together. Storages stay indivisible.
    scope_restore_batch_bytes: int = 0
    # Upper limit per complete storage admitted for offload. Zero disables the limit.
    max_offload_storage_bytes: int = 0
    skip_first_microbatches: int = 0

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ('h2d_backend', 'd2h_backend'):
                if value not in ('dma', 'dma_native'):
                    raise ValueError(f'{name} must be dma or dma_native')
                continue
            if name == 'prefetch_trigger':
                if value not in ('all', 'backward'):
                    raise ValueError('prefetch_trigger must be all or backward')
                continue
            if name in ('transfer_unit', 'forward_commit_unit'):
                choices = ('auto', 'scope', 'group', 'checkpoint') if name == 'forward_commit_unit' else ('auto', 'scope', 'group')
                if value not in choices:
                    raise ValueError(f'{name} must be one of {choices}')
                continue
            if name in ('reload_on_compute_stream', 'skip_retained_inputs', 'use_save_events'):
                if not isinstance(value, bool):
                    raise ValueError(f'{name} must be a bool')
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a non-negative integer, got {value!r}')

    def restore_unit(self, *, pipeline):
        return ('scope' if pipeline else 'group') if self.transfer_unit == 'auto' else self.transfer_unit

    def commit_unit(self, *, pipeline):
        if self.forward_commit_unit == 'checkpoint':
            return 'group'
        return self.restore_unit(pipeline=pipeline) if self.forward_commit_unit == 'auto' else self.forward_commit_unit
