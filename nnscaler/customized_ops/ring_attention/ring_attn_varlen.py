#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Tuple, List, Dict, Optional
import torch
import os
from torch import Tensor
import torch.distributed as dist
import warnings

from nnscaler.graph.parser.register import register_op
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.ir import IRTensor
from nnscaler.runtime.device import DeviceGroup
from .core.ring_attn_varlen_implementation import llama3_flash_attn_prepare_cu_seqlens, llama3_flash_attn_varlen_func
from .core.torch_varlen_fallback import torch_flash_attn_varlen_func
from .core.utils import call_flash_attn_cute_varlen_func, gen_head_anno, get_arg_by_name
from .varlen_utils import (
    select_sequence_group_cu_seqlens,
    shuffle_varlen,
    unshuffle_varlen,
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

# Try to import TransformerEngine with version check and optional CP enable via env var.
# Usage control:
#   Set environment variable ENABLE_TE_CP=1 to enable TransformerEngine context-parallel (CP) attention.
#   Default (unset or 0) will disable CP usage even if TE is installed.
_HAS_TRANSFORMER_ENGINE = False
_TE_VERSION_OK = False
attn_forward_func_with_cp = None

# Read environment variable switch (string compare to '1').
_ENABLE_TE_CP = os.getenv("ENABLE_TE_CP", "0") == "1"

try:
    import transformer_engine
    _HAS_TRANSFORMER_ENGINE = True
    
    # Check version - require 2.2.0+
    try:
        from packaging import version
        te_version = version.parse(transformer_engine.__version__)
        required_version = version.parse("2.2.0")
        _TE_VERSION_OK = te_version >= required_version
        
        if _TE_VERSION_OK:
            # Try different import paths for different versions
            try:
                # For v2.5.0+
                from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import attn_forward_func_with_cp
            except ImportError:
                try:
                    # For v2.2.0-v2.4.x
                    from transformer_engine.pytorch.attention import attn_forward_func_with_cp
                except ImportError:
                    warnings.warn(
                        "TransformerEngine attention module not available or incompatible. "
                        "Falling back to basic ring attention implementation."
                    )
        else:
            warnings.warn(
                f"TransformerEngine version {transformer_engine.__version__} is too old. "
                f"Require 2.2.0+. Falling back to basic ring attention implementation."
            )
    except ImportError:
        # packaging not available, try to import anyway
        try:
            # Try different import paths for different versions
            try:
                # For v2.5.0+
                from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import attn_forward_func_with_cp
            except ImportError:
                # For v2.2.0-v2.4.x
                from transformer_engine.pytorch.attention import attn_forward_func_with_cp
            _TE_VERSION_OK = True
        except (ImportError, AttributeError):
            warnings.warn(
                "TransformerEngine attention module not available or incompatible. "
                "Falling back to basic ring attention implementation."
            )
            
except ImportError:
    warnings.warn(
        "TransformerEngine not found. Falling back to basic ring attention implementation. "
        "For better performance with context parallelism, install TransformerEngine 2.2.0+."
    )


def get_transformer_engine_info() -> Dict[str, any]:
    """Get information about TransformerEngine availability and version."""
    return {
        "has_transformer_engine": _HAS_TRANSFORMER_ENGINE,
        "version_ok": _TE_VERSION_OK,
    "has_cp_function": attn_forward_func_with_cp is not None,
    "env_enable_cp": _ENABLE_TE_CP,
        "version": getattr(transformer_engine, "__version__", None) if _HAS_TRANSFORMER_ENGINE else None,
        "required_version": "2.2.0+",
    }


def print_transformer_engine_status():
    """Print TransformerEngine status for debugging."""
    info = get_transformer_engine_info()
    print("TransformerEngine Status:")
    print(f"  - Available: {info['has_transformer_engine']}")
    if info['has_transformer_engine']:
        print(f"  - Version: {info['version']}")
        print(f"  - Version OK (>= 2.2.0): {info['version_ok']}")
        print(f"  - CP Function Available: {info['has_cp_function']}")
    else:
        print(f"  - Required Version: {info['required_version']}")
    print(f"  - Env ENABLE_TE_CP=1: {info['env_enable_cp']}")
    print(f"  - Will use TE CP: {info['has_transformer_engine'] and info['version_ok'] and info['has_cp_function'] and info['env_enable_cp']}")


def wrap_ring_attn_varlen_func(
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
        use_cute:  bool = False,
        process_group: Tuple[int] = None,
        return_lse: bool = False,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        *,
        sequence_parallel_size: int = None,
        sequence_group_count: int = 1,
):
    """Run variable-length attention with optional ring context parallelism.

    Args:
        q: Query tensor with shape ``[total_q, query_heads, head_dim]``.
        k: Key tensor with shape ``[total_k, key_heads, head_dim]``.
        v: Value tensor with shape ``[total_k, value_heads, head_dim]``.
        cu_seqlens_q: Prefix sums describing packed query sequences.
        cu_seqlens_k: Prefix sums describing packed key/value sequences.
        alibi_slopes: Optional ALiBi slopes passed to FlashAttention.
        dropout_p: Attention dropout probability.
        softmax_scale: Optional scale applied before softmax.
        causal: Whether to apply causal attention masking.
        window_size: Left and right sliding-window sizes; ``(-1, -1)`` disables it.
        deterministic: Whether to use deterministic FlashAttention backward.
        return_attn_probs: Unsupported FlashAttention compatibility argument.
        enable_ring: Whether context-parallel ring attention is enabled.
        use_cute: Whether to use the FlashAttention CUTE implementation.
        process_group: Global ranks generated by nnScaler for this attention group.
        return_lse: Whether to return softmax log-sum-exp with the output.
        max_seqlen_q: Optional maximum query sequence length.
        max_seqlen_k: Optional maximum key/value sequence length.
        sequence_parallel_size: Expected number of ranks in each sequence group.
        sequence_group_count: Number of independent sequence groups in the metadata.

    Returns:
        The attention output, or ``(output, softmax_lse)`` when ``return_lse`` is true.
    """
    assert not return_attn_probs, "return_attn_probs is not supported in ring-attention"
    if int(sequence_group_count) < 1:
        raise ValueError("sequence_group_count must be >= 1")
    selected_sequence_group = False
    if process_group is not None and enable_ring:
        if sequence_parallel_size is not None and len(process_group) != sequence_parallel_size:
            raise ValueError(
                f"Generated process group size {len(process_group)} does not match "
                f"sequence_parallel_size={sequence_parallel_size}"
            )
        if int(sequence_group_count) > 1:
            # This must happen before the local fast path below: a one-rank
            # sequence group still owns only one shard of the combined metadata.
            cu_seqlens_q = select_sequence_group_cu_seqlens(
                cu_seqlens_q, process_group, sequence_group_count)
            cu_seqlens_k = select_sequence_group_cu_seqlens(
                cu_seqlens_k, process_group, sequence_group_count)
            selected_sequence_group = True
    if selected_sequence_group:
        # PP down-sampling selects lane-local metadata here, so caller-provided
        # maxima for the unselected metadata are no longer valid.
        max_seqlen_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()
        max_seqlen_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()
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
        else:
            fn = (
                torch_flash_attn_varlen_func
                if (flash_attn_varlen_func is _fa_varlen_func and not q.is_cuda)
                else flash_attn_varlen_func
            )
            result = fn(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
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

    assert len(q.shape) == 3, "q must have shape [total_q, qh, dim]"
    assert len(k.shape) == 3, "k must have shape [total_k, kh, dim]"
    assert len(v.shape) == 3, "v must have shape [total_k, vh, dim]"
    total_q, qheads, qdim = q.shape
    total_k, kheads, kdim = k.shape
    total_v, vheads, vdim = v.shape
    assert total_q == total_k == total_v, "total_q, total_k and total_v must be the same"
    assert kheads == vheads, "number of k and v heads must be the same"
    assert qheads % kheads == 0, "number of q heads must be a multiple of k heads"
    assert qdim == kdim == vdim, "dimension must be the same"

    local_process_group = DeviceGroup().get_group(process_group)
    local_rank = dist.get_rank(local_process_group)
    local_world_size = dist.get_world_size(local_process_group)
    assert local_world_size == len(process_group), "local_world_size should be the same with process_group size"

    if local_process_group is None:
        local_process_group = dist.group.WORLD

    if window_size == (-1, -1) and not use_cute:
        # Use TransformerEngine with context parallelism if available and version is OK
        # Only use TransformerEngine CP path if env flag is enabled
        te_cp_available = (
            _ENABLE_TE_CP
            and _HAS_TRANSFORMER_ENGINE
            and _TE_VERSION_OK
            and attn_forward_func_with_cp is not None
        )
        if te_cp_available and not return_lse:
            shuffled_q = shuffle_varlen(q, cu_seqlens_q, process_group, local_process_group)
            shuffled_k = shuffle_varlen(k, cu_seqlens_k, process_group, local_process_group)
            shuffled_v = shuffle_varlen(v, cu_seqlens_k, process_group, local_process_group)

            te_cu_seqlens_q = cu_seqlens_q.clone()
            te_cu_seqlens_k = cu_seqlens_k.clone()
            te_cu_seqlens_q = torch.cat(
                [
                    te_cu_seqlens_q,
                    torch.tensor([cu_seqlens_q[-1].item()], dtype=te_cu_seqlens_q.dtype, device=te_cu_seqlens_q.device)
                ]
            )
            te_cu_seqlens_k = torch.cat(
                [
                    te_cu_seqlens_k,
                    torch.tensor([cu_seqlens_k[-1].item()], dtype=te_cu_seqlens_k.dtype, device=te_cu_seqlens_k.device)
                ]
            )
            shuffled_output = attn_forward_func_with_cp(
                True,
                shuffled_q,
                shuffled_k,
                shuffled_v,
                te_cu_seqlens_q,
                te_cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                te_cu_seqlens_q,
                te_cu_seqlens_k,
                dropout_p,
                local_process_group,
                process_group,
                # TODO: optimize the stream usage
                torch.cuda.current_stream(),
                "p2p", # "all_gather" version cannot work with thd format
                qkv_format="thd",
                attn_mask_type="padding_causal" if causal else "padding",
            )
            output = unshuffle_varlen(shuffled_output, cu_seqlens_q, process_group, local_process_group)
            return output
        else:
            # Fallback to basic ring attention implementation
            if _ENABLE_TE_CP:
                # TransformerEngine CP currently returns only attention output,
                # while return_lse=True is annotated as a real tensor output.
                if return_lse and te_cp_available:
                    warnings.warn(
                        "ENABLE_TE_CP=1 ignored for return_lse=True because TransformerEngine CP attention "
                        "does not return softmax_lse. Falling back to basic ring attention implementation."
                    )
                else:
                    # User requested CP but TE unavailable/incompatible
                    warnings.warn(
                        "ENABLE_TE_CP=1 set but TransformerEngine CP attention unavailable (missing or incompatible). "
                        "Falling back to basic ring attention implementation."
                    )
            # If not enabled, remain silent (no warning spam) unless TE missing earlier already warned.

    (
        local_cu_seqlens_q,
        local_cu_seqlens_k,
        local_max_seqlen_q,
        local_max_seqlen_k,
        local_k_slice,
    ) = llama3_flash_attn_prepare_cu_seqlens(
        cu_seqlens_q,
        causal=causal,
        rank=local_rank,
        world_size=local_world_size,
    )

    out, softmax_lse = llama3_flash_attn_varlen_func(
        q,
        k,
        v,
        local_cu_seqlens_q,
        local_cu_seqlens_k,
        max_seqlen_q if use_cute else local_max_seqlen_q,
        max_seqlen_k if use_cute else local_max_seqlen_k,
        heads_k_stride=1,
        local_k_slice=local_k_slice,
        dropout_p=dropout_p,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        group=local_process_group,
        use_cute=use_cute,
    )

    return (out, softmax_lse) if return_lse else out


def emit_ring(node: IRDimops, args: List[str], kwargs: Dict[str, str], runtime_devid: int, plan_ndevs: int, runtime_ndevs: int) -> str:
    """Special rule to generate ring_attn node"""

    signature = node.signature

    offset = (runtime_devid // plan_ndevs) * plan_ndevs
    remainder = runtime_devid % plan_ndevs

    kw_pairs = list()
    for key, val in kwargs.items():
        code = f'{key}={val}'
        kw_pairs.append(code)

    sub_input = node.inputs()[0]
    full_input = sub_input.parent
    partition_dims = [(i, f // s) for i, (s, f) in enumerate(zip(sub_input.shape, full_input.shape)) if s != f]
    unsupported_dims = [d for d, _ in partition_dims if d not in (0, 1)]
    if unsupported_dims:
        raise ValueError(f'unsupported partition dim: {partition_dims}')
    dim_degrees = dict(partition_dims)
    seq_deg = dim_degrees.get(0, 1)
    if seq_deg == 1:
        kw_pairs.append("process_group=None")
    else:
        # the synchronization should occur across scaleunits
        num = seq_deg
        if len(partition_dims) > 1 and getattr(sub_input, "indmap", None):
            start, end = tuple(sub_input.indmap)[0]
            span = end - start
            if span > 0 and (start // span) != (remainder % num):
                raise ValueError(
                    f"2D CP x TP requires CP along contiguous inner device ranks "
                    f"(expected sequence chunk {remainder % num}, got {start // span} on dev {runtime_devid})"
                )
        configured_group_size = kwargs.get('sequence_parallel_size')
        group_size = (
            num if configured_group_size in (None, 'None')
            else int(configured_group_size)
        )
        if group_size < 1 or num % group_size != 0:
            raise ValueError(
                f'sequence_parallel_size must divide the sequence partition degree, '
                f'got sequence_parallel_size={group_size}, partition_degree={num}')
        group_count = int(kwargs.get('sequence_group_count', '1'))
        if group_count != num // group_size:
            raise ValueError(
                f'sequence_group_count must equal partition_degree // sequence_parallel_size, '
                f'got sequence_group_count={group_count}, partition_degree={num}, '
                f'sequence_parallel_size={group_size}')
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
    output_anno = f'l {q_anno} vd^'
    return_lse = get_arg_by_name(
        wrap_ring_attn_varlen_func,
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
    if return_lse:
        # return_lse=True is annotated as a real tensor output: [num_heads, total_q].
        output_anno += f', {q_anno} l'
    return f'l {q_anno} hd^, l {kv_anno} hd^, l {kv_anno} vd^, e^, e^, {alibi_anno} -> {output_anno}'


def input_gen_fn(node: IRDimops):
    inputs = []
    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    seqlen_q = node.inputs()[0].shape[0]
    seqlen_k = node.inputs()[1].shape[0]
    for i, t in enumerate(node.inputs()):
        if i < 3:  # query, key, value
            inputs.append(torch.randn(t.shape, dtype=t.dtype, device=device, requires_grad=t.requires_grad))
        elif i == 3:  # cu_seqlens_q
            inputs.append(torch.tensor([0, seqlen_q], dtype=torch.int32, device=device))
        elif i == 4:  # cu_seqlens_k
            inputs.append(torch.tensor([0, seqlen_k], dtype=torch.int32, device=device))
        elif i == 5:  # optional alibi_slopes
            if isinstance(t, IRTensor):
                inputs.append(torch.randn(t.shape, dtype=t.dtype, device=device, requires_grad=t.requires_grad))
            else:
                inputs.append(None)
        else:  # other kwargs, use defaults
            break
    return tuple(inputs)


def _ring_attn_varlen_fake(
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
    *,
    sequence_parallel_size: int = None,
    sequence_group_count: int = 1,
):
    assert not return_attn_probs, "return_attn_probs is not supported in ring-attention"
    if int(sequence_group_count) < 1:
        raise ValueError("sequence_group_count must be >= 1")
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
    fake_fn=_ring_attn_varlen_fake,
)(wrap_ring_attn_varlen_func)
