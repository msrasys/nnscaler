#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor

from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.parser.register import register_op
from nnscaler.ir import IRTensor
from nnscaler.runtime.adapter.nn import allgather_reducescatter
from nnscaler.runtime.device import DeviceGroup

from .core.torch_varlen_fallback import torch_flash_attn_varlen_func
from .core.utils import call_flash_attn_cute_varlen_func, gen_head_anno, get_arg_by_name
from .core.zigzag_allgather_attn_varlen_implementation import (
    zigzag_allgather_attn_varlen_func,
)

try:
    from flash_attn import flash_attn_varlen_func as _fa_varlen_func
except ImportError:
    _fa_varlen_func = None

flash_attn_varlen_func = (
    _fa_varlen_func if _fa_varlen_func is not None else torch_flash_attn_varlen_func
)

try:
    from flash_attn.cute import flash_attn_varlen_func as flash_attn_cute_varlen_func
except ImportError:
    flash_attn_cute_varlen_func = None


def wrap_zigzag_allgather_attn_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    alibi_slopes: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Tensor = None,
    causal: bool = False,
    window_size: Tuple[int] = (-1, -1),
    deterministic: bool = False,
    return_attn_probs: bool = False,
    enable_ring: bool = True,
    use_cute: bool = False,
    process_group: Tuple[int] = None,
    return_lse: bool = False,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    cp_size: Optional[int] = None,
    cp_sharded_kv: bool = False,
    kv_is_gathered: bool = False,
    require_full_plan_sequence_partition: bool = False,
):
    assert not return_attn_probs, "return_attn_probs is not supported"
    if cp_size is not None:
        if int(cp_size) < 1:
            raise ValueError(f"cp_size must be >= 1, got {cp_size}")
        if process_group is not None and enable_ring and len(process_group) != int(cp_size):
            raise ValueError(
                f"process_group size ({len(process_group)}) must match cp_size ({cp_size})"
            )
        if int(cp_size) == 1:
            enable_ring = False

    if max_seqlen_q is None:
        max_seqlen_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()
    if max_seqlen_k is None:
        max_seqlen_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()

    if process_group is None or len(process_group) == 1 or not enable_ring:
        if use_cute:
            assert flash_attn_cute_varlen_func is not None, "flash_attn.cute is not available"
            cute_window_size = tuple(None if w == -1 else w for w in window_size)
            return call_flash_attn_cute_varlen_func(
                flash_attn_cute_varlen_func,
                q, k, v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=cute_window_size,
                deterministic=deterministic,
                return_lse=return_lse,
            )

        fn = (
            torch_flash_attn_varlen_func
            if (flash_attn_varlen_func is _fa_varlen_func and not q.is_cuda)
            else flash_attn_varlen_func
        )
        result = fn(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=bool(return_lse),
        )
        if return_lse:
            output, softmax_lse, _ = result
            return output, softmax_lse
        return result

    if cp_sharded_kv and not kv_is_gathered:
        ranks = tuple(process_group)
        k = allgather_reducescatter(k, dim=0, ranks=ranks)
        v = allgather_reducescatter(v, dim=0, ranks=ranks)

    local_process_group = DeviceGroup().get_group(process_group)
    if local_process_group is None:
        local_process_group = dist.group.WORLD

    return zigzag_allgather_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        process_group=local_process_group,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        use_cute=use_cute,
        return_lse=return_lse,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )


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


def flash_attention_anno(query_states, key_states, value_states, cu_seqlens_q, cu_seqlens_k, alibi_slopes, *args, **kwargs) -> str:
    q_anno, kv_anno = gen_head_anno(query_states, key_states, value_states, head_pos=1)
    alibi_anno = f'{q_anno}' if isinstance(alibi_slopes, IRTensor) else '?'
    output_anno = f"l {q_anno} vd^"
    return_lse = get_arg_by_name(
        wrap_zigzag_allgather_attn_varlen_func,
        "return_lse",
        False,
        query_states,
        key_states,
        value_states,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        *args,
        **kwargs,
    )
    cp_sharded_kv = get_arg_by_name(
        wrap_zigzag_allgather_attn_varlen_func,
        "cp_sharded_kv",
        False,
        query_states,
        key_states,
        value_states,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        *args,
        **kwargs,
    )
    kv_is_gathered = get_arg_by_name(
        wrap_zigzag_allgather_attn_varlen_func,
        "kv_is_gathered",
        False,
        query_states,
        key_states,
        value_states,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        *args,
        **kwargs,
    )
    kv_seq_anno = "l" if (cp_sharded_kv and not kv_is_gathered) else "al^"
    if return_lse:
        # return_lse=True is annotated as a real tensor output: [num_heads, total_q].
        output_anno += f", {q_anno} l"
    return f"l {q_anno} hd^, {kv_seq_anno} {kv_anno} hd^, {kv_seq_anno} {kv_anno} vd^, e^, e^, {alibi_anno} -> {output_anno}"


def input_gen_fn(node: IRDimops):
    inputs = []
    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    seqlen_q = node.inputs()[0].shape[0]
    seqlen_k = node.inputs()[1].shape[0]
    for i, t in enumerate(node.inputs()):
        if i < 3:
            inputs.append(torch.randn(t.shape, dtype=t.dtype, device=device, requires_grad=t.requires_grad))
        elif i == 3:
            inputs.append(torch.tensor([0, seqlen_q], dtype=torch.int32, device=device))
        elif i == 4:
            inputs.append(torch.tensor([0, seqlen_k], dtype=torch.int32, device=device))
        elif i == 5:  # optional alibi_slopes
            if isinstance(t, IRTensor):
                inputs.append(torch.randn(t.shape, dtype=t.dtype, device=device, requires_grad=t.requires_grad))
            else:
                inputs.append(None)
        else:
            break
    return tuple(inputs)


def _zigzag_allgather_attn_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    alibi_slopes: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Tensor = None,
    causal: bool = False,
    window_size: Tuple[int] = (-1, -1),
    deterministic: bool = False,
    return_attn_probs: bool = False,
    enable_ring: bool = True,
    use_cute: bool = False,
    process_group: Tuple[int] = None,
    return_lse: bool = False,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    cp_size: Optional[int] = None,
    cp_sharded_kv: bool = False,
    kv_is_gathered: bool = False,
    require_full_plan_sequence_partition: bool = False,
):
    assert not return_attn_probs, "return_attn_probs is not supported"
    if cp_size is not None and int(cp_size) < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}")
    needs_grad = torch.is_grad_enabled() and any(
        isinstance(t, Tensor) and t.is_floating_point() and t.requires_grad
        for t in (q, k, v, alibi_slopes)
    )
    out = torch.empty(
        (q.shape[0], q.shape[1], v.shape[2]),
        dtype=q.dtype,
        device=q.device,
        requires_grad=needs_grad,
    )
    if return_lse:
        lse = torch.empty(
            (q.shape[1], q.shape[0]),
            dtype=torch.float32,
            device=q.device,
            requires_grad=needs_grad,
        )
        return out, lse
    return out


register_op(
    flash_attention_anno,
    emit_fn=emit_ring,
    input_gen_fn=input_gen_fn,
    fake_fn=_zigzag_allgather_attn_fake,
)(wrap_zigzag_allgather_attn_varlen_func)
