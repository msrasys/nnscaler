# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Restore deduplicated optimizer tensors directly into their destination storage."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist


DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024


def _copy_flat_slice(dst: torch.Tensor, src: torch.Tensor, offset: int):
    """Copy a logical C-order interval without materializing a flattened strided source."""
    if src.is_contiguous():
        dst.copy_(src.view(-1).narrow(0, offset, dst.numel()))
    elif src.ndim == 1:
        dst.copy_(src.narrow(0, offset, dst.numel()))
    else:
        # A strided interval contains at most two partial rows and one
        # rectangular middle region. Recurse only for the partial rows.
        width = src.numel() // src.shape[0]
        row, start = divmod(offset, width)
        if start:
            count = min(width - start, dst.numel())
            _copy_flat_slice(dst[:count], src[row], start)
            dst = dst[count:]
            row += 1
        rows, tail = divmod(dst.numel(), width)
        if rows:
            block = src[row:row + rows]
            dst[:rows * width].view(block.shape).copy_(block)
        if tail:
            _copy_flat_slice(dst[-tail:], src[row + rows], 0)


@torch.no_grad()
def broadcast_checkpoint_tensors(
    tensors: Sequence[torch.Tensor] | None,
    metadata: Sequence[tuple[tuple[int, ...], torch.dtype]],
    *,
    src: int,
    group: dist.ProcessGroup | None,
    device: torch.device,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    direct_cuda: Sequence[bool] | None = None,
) -> list[torch.Tensor]:
    """Broadcast tensors with identical shape/dtype metadata on each group member.

    Only the source supplies tensors. Small tensors use a single ordinary
    broadcast. Large CPU-to-CUDA transfers reuse two pinned buffers across
    tensors, overlapping the next copy with NCCL on the caller's stream.
    Communication uses slices of the final storage, including on receivers.
    All ranks must agree on ``direct_cuda``. A true entry means the source
    is already contiguous on its destination CUDA device and can be sent
    in-place in one collective, without any staging.
    """
    if chunk_bytes <= 0:
        raise ValueError('chunk_bytes must be positive')
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    is_source = dist.get_rank() == src
    if is_source and (tensors is None or len(tensors) != len(metadata)):
        raise ValueError('The source must supply one tensor per metadata entry')
    if direct_cuda is not None and len(direct_cuda) != len(metadata):
        raise ValueError('Expected one direct broadcast flag per metadata entry')
    if is_source:
        for i, (tensor, (shape, dtype)) in enumerate(zip(tensors, metadata)):
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError('Source tensor does not match checkpoint metadata')
            if direct_cuda is not None and direct_cuda[i] and not (
                tensor.is_cuda and tensor.device == device and tensor.is_contiguous()
            ):
                raise ValueError('Direct broadcast requires a contiguous resident CUDA tensor')
    if dist.get_world_size(group) == 1:
        return [tensor.to(device) for tensor in tensors]

    # Prepare small tensors before issuing any collectives. Otherwise each
    # blocking H2D copy waits for the preceding NCCL broadcast on this stream.
    result = []
    for i, (shape, dtype) in enumerate(metadata):
        if is_source:
            source = tensors[i]
            if source.numel() * source.element_size() <= chunk_bytes:
                result.append(source.contiguous().to(device))
                continue
            if source.device == device and source.is_contiguous():
                result.append(source)
                continue
        result.append(torch.empty(shape, dtype=dtype, device=device))

    copy_stream = None
    completed = [None, None]
    slot = 0
    try:
        for i, target in enumerate(result):
            if target.numel() == 0:
                continue
            capacity = chunk_bytes // target.element_size()
            if not capacity:
                raise ValueError('chunk_bytes must hold at least one element')
            if target.numel() <= capacity or (direct_cuda is not None and direct_cuda[i]):
                dist.broadcast(target, src=src, group=group)
                continue

            flat = target.view(-1)
            source = tensors[i] if is_source else None
            pinned = device.type == 'cuda' and is_source and source.device.type == 'cpu'
            if pinned:
                if copy_stream is None:
                    copy_stream = torch.cuda.Stream(device=device)
                    staging = [torch.empty(chunk_bytes, dtype=torch.uint8, device='cpu', pin_memory=True)
                               for _ in range(2)]
                # Before writing on the copy stream, respect allocator reuse
                # and outstanding work on the caller's stream.
                current = torch.cuda.current_stream(device)
                copy_stream.wait_stream(current)
                target.record_stream(copy_stream)

            for offset in range(0, flat.numel(), capacity):
                dst = flat[offset:offset + capacity]
                if pinned:
                    if completed[slot] is not None:
                        completed[slot].synchronize()
                    buf = staging[slot][:dst.numel() * dst.element_size()].view(dst.dtype)
                    _copy_flat_slice(buf, source, offset)
                    with torch.cuda.stream(copy_stream):
                        dst.copy_(buf, non_blocking=True)
                    current.wait_stream(copy_stream)
                elif is_source and source is not target:
                    _copy_flat_slice(dst, source, offset)

                # A synchronous NCCL call inserts a dependency into the current
                # CUDA stream. Only the pinned sender reuses host storage.
                dist.broadcast(dst, src=src, group=group)
                if pinned:
                    if completed[slot] is None:
                        completed[slot] = torch.cuda.Event()
                    completed[slot].record(current)
                    slot = 1 - slot
    finally:
        # Also cover errors between an asynchronous H2D copy and its broadcast.
        if copy_stream is not None:
            copy_stream.synchronize()
        for event in completed:
            if event is not None:
                event.synchronize()
    return result
