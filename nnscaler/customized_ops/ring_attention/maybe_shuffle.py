#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor

from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.parser.register import register_op
from nnscaler.runtime.device import DeviceGroup

from .varlen_utils import shuffle_varlen, unshuffle_varlen


def _get_cp_ranks(process_group) -> List[int]:
    if hasattr(dist, "get_process_group_ranks") and process_group is not None and process_group is not dist.group.WORLD:
        try:
            return list(dist.get_process_group_ranks(process_group))
        except Exception:
            pass
    world_size = dist.get_world_size(process_group)
    if process_group is None or process_group is dist.group.WORLD:
        return list(range(world_size))
    return [dist.get_global_rank(process_group, rank) for rank in range(world_size)]


def _resolve_local_process_group(process_group: Tuple[int]):
    local_process_group = DeviceGroup().get_group(process_group)
    if local_process_group is None:
        local_process_group = dist.group.WORLD
    return local_process_group


def _validate_cp_size(cp_size: Optional[int], process_group: Optional[Tuple[int]], enable_ring: bool) -> bool:
    if cp_size is not None:
        if int(cp_size) < 1:
            raise ValueError(f"cp_size must be >= 1, got {cp_size}")
        if process_group is not None and enable_ring and len(process_group) != int(cp_size):
            raise ValueError(
                f"process_group size ({len(process_group)}) must match cp_size ({cp_size})"
            )
        if int(cp_size) == 1:
            return False
    return enable_ring


def wrap_maybe_shuffle(
    hidden_states: Tensor,
    cu_seqlens: Tensor,
    enable_ring: bool = True,
    process_group: Tuple[int] = None,
    cp_size: Optional[int] = None,
    require_full_plan_sequence_partition: bool = False,
):
    enable_ring = _validate_cp_size(cp_size, process_group, enable_ring)
    if process_group is None or len(process_group) == 1 or not enable_ring:
        return hidden_states
    local_process_group = _resolve_local_process_group(process_group)
    cp_ranks = _get_cp_ranks(local_process_group)
    return shuffle_varlen(hidden_states, cu_seqlens, cp_ranks, local_process_group)


def wrap_maybe_unshuffle(
    hidden_states: Tensor,
    cu_seqlens: Tensor,
    enable_ring: bool = True,
    process_group: Tuple[int] = None,
    cp_size: Optional[int] = None,
    require_full_plan_sequence_partition: bool = False,
):
    enable_ring = _validate_cp_size(cp_size, process_group, enable_ring)
    if process_group is None or len(process_group) == 1 or not enable_ring:
        return hidden_states
    local_process_group = _resolve_local_process_group(process_group)
    cp_ranks = _get_cp_ranks(local_process_group)
    return unshuffle_varlen(hidden_states, cu_seqlens, cp_ranks, local_process_group)


def emit_ring(
    node: IRDimops,
    args: List[str],
    kwargs: Dict[str, str],
    runtime_devid: int,
    plan_ndevs: int,
    runtime_ndevs: int,
) -> str:
    signature = node.signature

    offset = (runtime_devid // plan_ndevs) * plan_ndevs
    remainder = runtime_devid % plan_ndevs

    kw_pairs = []
    for key, val in kwargs.items():
        kw_pairs.append(f"{key}={val}")

    sub_input = node.inputs()[0]
    full_input = sub_input.parent
    partition_dims = [(i, f // s) for i, (s, f) in enumerate(zip(sub_input.shape, full_input.shape)) if s != f]
    unsupported_dims = [d for d, _ in partition_dims if d not in (0, 1)]
    if unsupported_dims:
        raise ValueError(f"unsupported partition dim: {partition_dims}")
    dim_degrees = dict(partition_dims)
    seq_deg = dim_degrees.get(0, 1)
    require_full = kwargs.get("require_full_plan_sequence_partition") == "True"
    if require_full and plan_ndevs > 1:
        if seq_deg != plan_ndevs or len(partition_dims) != 1:
            raise ValueError(
                f"require_full_plan_sequence_partition=True requires sequence dim 0 "
                f"partitioned across all {plan_ndevs} plan devices, got {partition_dims}"
            )
    configured_cp_size = kwargs.get("cp_size")
    if seq_deg == 1:
        if configured_cp_size not in (None, "None") and int(configured_cp_size) > 1 and kwargs.get("enable_ring") != "False":
            raise ValueError(
                f"cp_size={configured_cp_size} requires sequence dim 0 partitioning, got {partition_dims}"
            )
        kw_pairs.append("process_group=None")
    else:
        num = seq_deg
        if len(partition_dims) > 1 and getattr(sub_input, "indmap", None):
            start, end = tuple(sub_input.indmap)[0]
            span = end - start
            if span > 0 and (start // span) != (remainder % num):
                raise ValueError(
                    f"2D CP x TP requires CP along contiguous inner device ranks "
                    f"(expected sequence chunk {remainder % num}, got {start // span} on dev {runtime_devid})"
                )
        group_size = num if configured_cp_size in (None, "None") else int(configured_cp_size)
        if group_size == 1 and configured_cp_size not in (None, "None") and int(configured_cp_size) == 1:
            kw_pairs.append("process_group=None")
        else:
            if group_size < 1 or num % group_size != 0:
                raise ValueError(
                    f"cp_size must divide sequence partition degree, got cp_size={group_size}, partition_degree={num}"
                )
            partition_start = remainder // num * num
            group_start = partition_start + (remainder % num) // group_size * group_size
            scale_unit_dev_ids = [
                local_rank + offset
                for local_rank in range(group_start, group_start + group_size)
            ]
            kw_pairs.append(f"process_group={scale_unit_dev_ids}")

    args = ", ".join(list(args) + kw_pairs)
    return f"{signature}({args})"


def maybe_anno(hidden_states, cu_seqlens, *args, **kwargs) -> str:
    return "l h, e^ -> l h"


def input_gen_fn(node: IRDimops):
    hidden_states = node.inputs()[0]
    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    seqlen = hidden_states.shape[0]
    return (
        (torch.randn if hidden_states.dtype.is_floating_point or hidden_states.dtype.is_complex else torch.zeros)(
            hidden_states.shape, dtype=hidden_states.dtype, device=device, requires_grad=hidden_states.requires_grad),
        torch.tensor([0, seqlen], dtype=torch.int32, device=device),
    )


def _maybe_shuffle_fake(
    hidden_states: Tensor,
    cu_seqlens: Tensor,
    enable_ring: bool = True,
    process_group: Tuple[int] = None,
    cp_size: Optional[int] = None,
    require_full_plan_sequence_partition: bool = False,
) -> Tensor:
    _validate_cp_size(cp_size, process_group, enable_ring)
    needs_grad = torch.is_grad_enabled() and hidden_states.is_floating_point() and hidden_states.requires_grad
    return torch.empty_like(hidden_states, requires_grad=needs_grad)


register_op(maybe_anno, emit_fn=emit_ring, input_gen_fn=input_gen_fn, fake_fn=_maybe_shuffle_fake)(wrap_maybe_shuffle)
register_op(maybe_anno, emit_fn=emit_ring, input_gen_fn=input_gen_fn, fake_fn=_maybe_shuffle_fake)(wrap_maybe_unshuffle)
