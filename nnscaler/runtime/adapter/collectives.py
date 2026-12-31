#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
This module offers the wrap of communication primitives
based on `torch.distributed`. The use of these primitives standalone is typically
for non-autograd (e.g., inference) scenarios.

Every collective is implemented using out-of-place semantics.
"""

from typing import List, Tuple, Optional
import warnings
import torch

from nnscaler.runtime.device import DeviceGroup
from nnscaler.profiler.timer import CudaTimer

from nnscaler.runtime.executor import AsyncCommHandler


def _get_group_ranks(group):
    # Older PyTorch versions do not treat None as WORLD in this query.
    return torch.distributed.get_process_group_ranks(
        group if group is not None else torch.distributed.group.WORLD)


def _all_to_all_destinations(ranks, dsts):
    if dsts is None:
        return ranks
    if sorted(ranks) != sorted(dsts):
        raise ValueError('AllToAll input and output layouts must contain the same devices')
    return dsts


def _async_output(like: torch.Tensor, shape: List[int]) -> torch.Tensor:
    """Preallocate the output of a collective that assembles its result after the wait.

    The returned buffer is both the async handle and the final output: the wait
    callback fills it in place instead of producing a new tensor. That keeps the
    handle a consumer holds valid after any number of waits, which matters when
    the same output feeds several segments or adapters, and lets `aexecute` mark
    requires_grad on the tensor the consumers actually read.
    """
    return like.new_empty(shape)


def _exchanged_shape(tensor: torch.Tensor, idim: int, odim: int, nranks: int) -> List[int]:
    """Output shape of all_to_all: `odim` is split across ranks, `idim` concatenated."""
    shape = list(tensor.shape)
    shape[odim] //= nranks
    shape[idim] *= nranks
    return shape


def _check_divisible(dim_size: int, nranks: int, op_name: str, dim: int) -> None:
    if dim_size % nranks != 0:
        raise RuntimeError(
            f'{op_name}: dimension {dim} of size {dim_size} is not divisible by {nranks}'
        )


def _sync_shape_p2p(
    tensor: Optional[torch.Tensor],
    shape: Tuple[Optional[int], ...],
    src: int,
    dsts,
    async_op: bool = False,
) -> Tuple[int, ...]:
    if None not in shape:
        return shape
    rank = torch.distributed.get_rank()
    dst_tuple = (dsts,) if isinstance(dsts, int) else tuple(dsts)
    device = torch.cuda.current_device()
    if rank == src:
        shape_t = torch.tensor(tensor.shape, dtype=torch.int64, device=device)
        works = [
            torch.distributed.isend(shape_t, dst, group=DeviceGroup().get_p2p_group(src, dst))
            for dst in dst_tuple
        ]
        if async_op:
            for work in works:
                AsyncCommHandler().hold_send(shape_t, work)
        else:
            for work in works:
                work.wait()
        return tuple(tensor.shape)
    if rank in dst_tuple:
        shape_t = torch.empty((len(shape),), dtype=torch.int64, device=device)
        torch.distributed.recv(shape_t, src, group=DeviceGroup().get_p2p_group(src, rank))
        return tuple(shape_t.tolist())
    return shape


def _sync_shape_broadcast(
    tensor: Optional[torch.Tensor],
    shape: Tuple[Optional[int], ...],
    src: int,
    group,
) -> Tuple[int, ...]:
    if None not in shape:
        return shape
    rank = torch.distributed.get_rank()
    device = torch.cuda.current_device()
    shape_t = (
        torch.tensor(tensor.shape, dtype=torch.int64, device=device)
        if rank == src
        else torch.empty((len(shape),), dtype=torch.int64, device=device)
    )
    torch.distributed.broadcast(shape_t, src, group=group)
    return tuple(tensor.shape) if rank == src else tuple(shape_t.tolist())


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A367 [held] A tensor received by move is a new buffer, so writes to it never reach the sender's
#   parameter
# - A375 [inconclusive] An async move send buffer is not mutated before the send completes.
# - A384 [violated] A tensor whose dim varies at runtime gets None in the move shape
# - A409 [violated] The static shape passed to move() equals the runtime shape of the sent tensor
# - A410 [violated] A send/recv size mismatch on the NCCL backend raises an error
# - A411 [held] After a truncated NCCL p2p transfer, later transfers on the same pair stay aligned
# - A479 [violated] A tensor passed to an async isend is not written until its work completes.
# - A482 [held] Synchronous send completes before the next segment writes the sent storage.
# - A492 [violated] The moved value on dst equals what the consumer would read in eager at
#   consumption time
# - A573 [violated] A recv with a too-large static buffer fails loudly
def move(tensor: Optional[torch.Tensor], shape: Tuple[Optional[int], ...], dtype: torch.dtype,
         src: int, dst: int, async_op=False):
    """
    Move a tensor from source device to destination device.
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    work = None
    group = DeviceGroup().get_p2p_group(src, dst)
    shape = _sync_shape_p2p(tensor, shape, src, dst, async_op=async_op)
    if rank == src:
        tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
        assert torch.is_tensor(tensor)
        if async_op:
            work = torch.distributed.isend(tensor, dst, group=group)
            # NOTE: we need to hold the work to AsyncCommHandler,
            # otherwise the tensor can be freed before the communication starts.
            AsyncCommHandler().hold_send(tensor, work)
        else:
            torch.distributed.send(tensor, dst, group=group)
    else:
        assert rank == dst
        tensor = torch.empty(shape, dtype=dtype,
            device=torch.cuda.current_device()
        )
        if async_op:
            work = torch.distributed.irecv(tensor, src, group=group)
            AsyncCommHandler().submit(tensor, [work])
        else:
            torch.distributed.recv(tensor, src, group=group)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return tensor


def move_object(obj, src: int, dst: int, async_op=False):
    """
    Move a non-tensor object from source device to destination device
    using send_object_list / recv_object_list.
    """
    if async_op:
        warnings.warn("Async move_object is not implemented yet. Will fallback to synchronous move_object.")

    CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    group = DeviceGroup().get_p2p_group(src, dst)
    if rank == src:
        torch.distributed.send_object_list([obj], dst=dst, group=group)
    else:
        assert rank == dst
        obj_list = [None]
        torch.distributed.recv_object_list(obj_list, src=src, group=group)
        obj = obj_list[0]
    CudaTimer().stop(field_name='comm', predefined=True)
    return obj


def all_reduce(tensor: torch.Tensor,
               ranks: List[int], async_op=False) -> torch.Tensor:
    """Allreduce"""
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
    tensor = tensor.detach().clone()
    group = DeviceGroup().get_group(ranks)

    if async_op:
        work = torch.distributed.all_reduce(tensor, group=group, async_op=True)
        AsyncCommHandler().submit(tensor, [work])
    else:
        torch.distributed.all_reduce(tensor, group=group)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return tensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A17 [held] Collectives concatenate / scatter in the order of the ranks list, not the backend
#   group order.
# - A497 [violated] The local input of an async all_gather is not modified between issue and wait
def all_gather(tensor: torch.Tensor, dim: int,
               ranks: Tuple[int], async_op=False) -> torch.Tensor:
    """Allgather"""
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
    group = DeviceGroup().get_group(ranks)
    tensor_list = [torch.empty_like(tensor) for _ in ranks]
    tensor_list[torch.distributed.get_rank(group)] = tensor.data
    work = torch.distributed.all_gather(tensor_list, tensor, group=group, async_op=async_op)
    group_ranks = _get_group_ranks(group)
    tensor_list = [tensor_list[group_ranks.index(rank)] for rank in ranks]
    shape = list(tensor.shape)
    shape[dim] *= len(ranks)
    otensor = _async_output(tensor, shape)

    def concat_gathered(out):
        with torch.no_grad():
            torch.cat(tuple(tensor_list), dim=dim, out=out)
        return out

    if work:
        AsyncCommHandler().submit(otensor, [work], concat_gathered)
    else:
        concat_gathered(otensor)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A17 [held] Collectives concatenate / scatter in the order of the ranks list, not the backend
#   group order.
def reduce_scatter(tensor: torch.Tensor, dim: int,
                   ranks: Tuple[int], async_op=False) -> torch.Tensor:
    """ReduceScatter"""
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    _check_divisible(tensor.shape[dim], len(ranks), 'reduce_scatter', dim)
    itensors = list(tensor.chunk(len(ranks), dim))
    for idx, t in enumerate(itensors):
        itensors[idx] = t.contiguous() if not t.is_contiguous() else t
    group = DeviceGroup().get_group(ranks)
    group_ranks = _get_group_ranks(group)
    # Input chunks follow the requested layout; the backend scatters in
    # communicator order. Map each destination rank to its logical chunk.
    itensors = [itensors[ranks.index(rank)] for rank in group_ranks]
    otensor = torch.empty_like(itensors[0], requires_grad=False)
    work = torch.distributed.reduce_scatter(otensor, itensors, group=group, async_op=async_op)
    if work:
        AsyncCommHandler().submit(otensor, [work])
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A17 [held] Collectives concatenate / scatter in the order of the ranks list, not the backend
#   group order.
def all_to_all(tensor: torch.Tensor, idim: int, odim: int,
               ranks: Tuple[int, ...], async_op=False, *, dsts: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    """
    All-to-all (but different with torch.distributed.all_to_all)

    1. Each device will split the tensor into `len(ranks)` chunks on `odim`
    2. Send each chunk to the corresponding device with `torch.distributed.all_to_all`.
    3. Concatenate the received chunks on `idim`.

    So the overall work is to change the tensor partitioning from `idim` to `odim`.

    Args:
        tensor (torch.Tensor): input tensor
        idim (int): the dimension to concatenate the received chunks
        odim (int): the dimension to split the tensor
        ranks (Tuple[int]): source ranks in input-shard order.
        async_op (bool): whether to use async communication
        dsts (Tuple[int], optional): destination ranks in output-shard order;
            defaults to ranks. Both layouts use the same communication group.

    Returns:
        torch.Tensor: the output tensor
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    _check_divisible(tensor.shape[odim], len(ranks), 'all_to_all', odim)
    dsts = _all_to_all_destinations(ranks, dsts)
    itensors = list(tensor.chunk(len(ranks), dim=odim))
    for idx, itensor in enumerate(itensors):
        itensors[idx] = itensor.contiguous() if not itensor.is_contiguous() else itensor
    group = DeviceGroup().get_group(ranks)
    group_ranks = _get_group_ranks(group)
    # RVDLayout orders ranks/dsts by shard indmaps, not numeric rank. For a
    # length-4 axis, ranks=(2, 1, 0, 3) places slices [0:1], [1:2], [2:3],
    # [3:4] on those ranks respectively. Send in dsts order and concatenate
    # in ranks order, translating both to/from the backend's group order.
    itensors = [itensors[dsts.index(rank)] for rank in group_ranks]
    otensors = [torch.empty_like(t) for t in itensors]
    work = torch.distributed.all_to_all(otensors, itensors, group=group, async_op=async_op)
    otensors = [otensors[group_ranks.index(rank)] for rank in ranks]
    otensor = _async_output(tensor, _exchanged_shape(tensor, idim, odim, len(ranks)))

    def all2all_callback(out):
        with torch.no_grad():
            torch.cat(tuple(otensors), dim=idim, out=out)
        return out

    if work:
        AsyncCommHandler().submit(otensor, [work], all2all_callback)
    else:
        all2all_callback(otensor)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


def all_to_all_single(tensor: torch.Tensor, idim: int, odim: int,
                      ranks: Tuple[int], async_op: bool = False, *,
                      dsts: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    """Single-buffer AllToAll with the same source/destination layouts as all_to_all."""
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    _check_divisible(tensor.shape[odim], len(ranks), 'all_to_all_single', odim)
    dsts = _all_to_all_destinations(ranks, dsts)
    otensor = _async_output(tensor, _exchanged_shape(tensor, idim, odim, len(ranks)))
    tensor = tensor.transpose(0, odim) if odim != 0 else tensor
    tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
    group = DeviceGroup().get_group(ranks)
    group_ranks = _get_group_ranks(group)
    if tuple(dsts) != tuple(group_ranks):
        chunks = tensor.chunk(len(ranks), dim=0)
        tensor = torch.cat([chunks[dsts.index(rank)] for rank in group_ranks], dim=0)
    received = torch.empty_like(tensor)
    work = torch.distributed.all_to_all_single(received, tensor, group=group, async_op=async_op)

    def all2all_callback(out):
        t = received
        t = t.transpose(0, odim) if odim != 0 else t
        chunks = t.chunk(len(ranks), dim=odim)
        with torch.no_grad():
            torch.cat([chunks[group_ranks.index(rank)] for rank in ranks], dim=idim, out=out)
        return out

    if work:
        AsyncCommHandler().submit(otensor, [work], all2all_callback)
    else:
        all2all_callback(otensor)

    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A127 [violated] An in-place write through a partitioned op on a replicated attribute reaches
#   every replica of the attribute
# - A366 [held] chunk returns a view of its input (an in-place write on it reaches the source)
def chunk(itensor: torch.Tensor, dim: int, ranks: Tuple[int], async_op=False) -> torch.Tensor:
    """
    split dimension in n chunks and take idx-th chunk

    ranks (Tuple[int]): the order of split tensor.
    """
    _check_divisible(itensor.shape[dim], len(ranks), 'chunk', dim)
    idx = tuple(ranks).index(torch.distributed.get_rank())
    with torch.no_grad():
        otensor = itensor.chunk(len(ranks), dim)[idx]
        otensor = otensor.detach()
    return otensor


def rdscatter(itensor: torch.Tensor, shape: Tuple[Optional[int], ...], dtype: torch.dtype,
              dim: int, src: int, dsts: Tuple[int], async_op=False):
    """
    RDScatter: split itensor at rank `src` along dim into `len(dsts)` chunks,
    and then send each chunk to `dst` devices.
    """
    if async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    shape = _sync_shape_p2p(itensor, shape, src, dsts, async_op=async_op)
    if rank == src:
        _check_divisible(itensor.shape[dim], len(dsts), 'rdscatter', dim)
        with torch.no_grad():
            otensors = itensor.chunk(len(dsts), dim)
            for dst, otensor in zip(dsts, otensors):
                otensor = otensor.contiguous() if not otensor.is_contiguous() else otensor
                group = DeviceGroup().get_p2p_group(src, dst)
                if async_op:
                    work = torch.distributed.isend(otensor, dst, group=group)
                    AsyncCommHandler().hold_send(otensor, work)
                else:
                    torch.distributed.send(otensor, dst, group=group)
        otensor = itensor
    else:
        assert rank in dsts
        _check_divisible(shape[dim], len(dsts), 'rdscatter', dim)
        shape = list(shape)
        shape[dim] = shape[dim] // len(dsts)
        otensor = torch.empty(
            shape, requires_grad=False, dtype=dtype,
            device=torch.cuda.current_device()
        )
        group = DeviceGroup().get_p2p_group(src, rank)
        if async_op:
            work = torch.distributed.irecv(otensor, src, group=group)
            AsyncCommHandler().submit(otensor, [work])
        else:
            torch.distributed.recv(otensor, src, group=group)
    if async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


def rvscatter(itensor: torch.Tensor, shape: Tuple[Optional[int], ...], dtype: torch.dtype,
              src: int, dsts: Tuple[int], async_op=False, *, ranks=None):
    """
    src: global rank
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    group = DeviceGroup().get_group(ranks if ranks is not None else (src,) + tuple(dsts))
    rank = torch.distributed.get_rank()
    shape = _sync_shape_broadcast(itensor, shape, src, group)
    tensor: torch.Tensor = itensor / len(dsts) if src == rank else torch.empty(
        shape,
        dtype=dtype,
        requires_grad=False,
        device=torch.cuda.current_device(),
    )
    tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
    work = torch.distributed.broadcast(tensor, src, group=group, async_op=async_op)
    if work:
        if rank == src:
            AsyncCommHandler().hold_send(tensor, work)
        else:
            AsyncCommHandler().submit(tensor, [work])
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return tensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A578 [held] All rdgather source shards have identical runtime shapes (shape synced from srcs[0]
#   only)
def rdgather(itensor: torch.Tensor, shape: Tuple[Optional[int], ...], dtype: torch.dtype,
             dim: int, srcs: Tuple[int], dst: int, async_op=False):
    """
    @param srcs Tuple[int]: global rank of each source device
    @param dst int: global rank of destination device
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    # All source shards are assumed to have identical shapes (guaranteed by uniform partitioning),
    # so syncing from `srcs[0]` suffices to size every receive buffer on `dst`.
    shape = _sync_shape_p2p(itensor, shape, srcs[0], dst, async_op=async_op)
    if rank == dst:
        recv_tensors, works = [], []
        for src in srcs:
            tensor = torch.empty(shape, dtype=dtype, device=torch.cuda.current_device())
            recv_tensors.append(tensor)
            group = DeviceGroup().get_p2p_group(src, dst)
            if async_op:
                work = torch.distributed.irecv(tensor, src, group=group)
                works.append(work)
            else:
                work = torch.distributed.recv(tensor, src, group=group)

        gathered_shape = list(shape)
        gathered_shape[dim] *= len(srcs)
        otensor = _async_output(recv_tensors[0], gathered_shape)

        def rdgather_callback(out):
            with torch.no_grad():
                torch.cat(tuple(recv_tensors), dim=dim, out=out)
            return out

        if async_op:
            AsyncCommHandler().submit(otensor, works, rdgather_callback)
        else:
            rdgather_callback(otensor)
    else:
        assert rank in srcs
        otensor = itensor.contiguous() if not itensor.is_contiguous() else itensor
        group = DeviceGroup().get_p2p_group(rank, dst)
        if async_op:
            work = torch.distributed.isend(otensor, dst, group=group)
            AsyncCommHandler().hold_send(otensor, work)
        else:
            torch.distributed.send(otensor, dst, group=group)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return otensor


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A47 [violated] A reduce-based adapter leaves its input tensor unchanged on non-destination
#   ranks.
# - A107 [violated] An adapter must not modify its input tensor on any rank.
def rvgather(itensor: torch.Tensor, shape: Tuple[Optional[int], ...], dtype: torch.dtype,
             srcs: Tuple[int], dst: int, async_op=False, *, ranks=None):
    """
    @param srcs Tuple[int]: global rank of each source device
    @param dst int: global rank of destination device
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    group = DeviceGroup().get_group(ranks if ranks is not None else tuple(srcs) + (dst,))
    shape = _sync_shape_broadcast(itensor, shape, srcs[0], group)
    tensor = torch.zeros(
        shape,
        dtype=dtype,
        requires_grad=False,
        device=torch.cuda.current_device(),
    ) if rank == dst else itensor
    tensor = tensor.contiguous() if not tensor.is_contiguous() else tensor
    work = torch.distributed.reduce(tensor, dst, group=group, async_op=async_op)
    if work:
        if rank == dst:
            AsyncCommHandler().submit(tensor, [work])
        else:
            AsyncCommHandler().hold_send(tensor, work)
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return tensor


def broadcast(itensor: torch.Tensor, shape: Tuple[Optional[int], ...], dtype: torch.dtype,
              src: int, ranks: List[int], async_op=False) -> torch.Tensor:
    """
    Broadcast
    @param src: the global rank that holds tensor for broadcasting
    """
    if not async_op:
        CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    group = DeviceGroup().get_group(ranks)
    shape = _sync_shape_broadcast(itensor, shape, src, group)
    if rank == src:
        tensor = itensor.contiguous() if not itensor.is_contiguous() else itensor
    else:
        assert rank in ranks
        tensor = torch.empty(shape,
            device=torch.cuda.current_device(), requires_grad=False, dtype=dtype)
    work = torch.distributed.broadcast(tensor, src, group=group, async_op=async_op)
    if work:
        if rank == src:
            AsyncCommHandler().hold_send(tensor, work)
        else:
            AsyncCommHandler().submit(tensor, [work])
    if not async_op:
        CudaTimer().stop(field_name='comm', predefined=True)
    return tensor


def broadcast_object(obj, src: int, ranks: List[int], async_op=False):
    """
    Broadcast a non-tensor object using broadcast_object_list.
    """
    if async_op:
        raise NotImplementedError("Async broadcast_object is not implemented yet")

    if src not in ranks:
        raise ValueError(f"src {src} must be in ranks {ranks}")

    CudaTimer().start(field_name='comm', predefined=True)
    rank = torch.distributed.get_rank()
    group = DeviceGroup().get_group(ranks)
    if rank == src:
        torch.distributed.broadcast_object_list([obj], src=src, group=group)
    else:
        assert rank in ranks
        obj_list = [None]
        torch.distributed.broadcast_object_list(obj_list, src=src, group=group)
        obj = obj_list[0]

    CudaTimer().stop(field_name='comm', predefined=True)
    return obj
