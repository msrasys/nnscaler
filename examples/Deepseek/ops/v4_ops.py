# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom nnScaler operators for DeepSeek-V4 (284B Flash & 1.6T Pro).

Covers:
  1. `deepseek_v4_sink_attn`:
     Head-parallel shared-KV (`num_key_value_heads = 1`) attention with per-head learnable
     attention `sinks` (`[H]`). Avoids materializing `repeat_kv(kv, H)` (`128x` KV memory
     saving on V4-Pro `head_dim=512`) and shards cleanly across `h` (`TP`) while keeping
     shared single-head `kv` (`[B, 1, S_kv, D]`) replicated in forward with automatic
     backward `AllReduce`.
  2. `deepseek_v4_grouped_linear`:
     Group-parallel low-rank attention output projection (`self_attn.o_a_proj`,
     `n_groups = o_groups`) annotated `b s (g hp^) d^, (g r^) in^ -> b s (g r^)` so
     `o_a_proj` shards directly along `tp_col` (`g`) without extra `AllGather` between
     `deepseek_v4_sink_attn` and `self_attn.o_b_proj` (`tp_row`).
  3. `deepseek_v4_hca_block_bias` & `deepseek_v4_csa_block_bias`:
     `@torch.no_grad()` causal / Lightning-Indexer sparse block-bias builders returning
     `[B, 1, S, W]` additive masks (`0.0` valid, `-inf` masked) without emitting raw `-inf`
     Python identifiers or broadcasted 4D matmul / dynamic `scatter_` into traced IR.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from nnscaler.graph.parser.register import CustomizedOps, register_op
from nnscaler.ir.cten import IRTensor


def apply_v4_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Pure-`IRDimops` equivalent of `modeling_deepseek_v4.apply_rotary_pos_emb`.

    Replaces `cos.repeat_interleave(2, dim=-1)` with single-input
    `cos.unsqueeze(-1).expand(*cos.shape, 2).flatten(-2)` so `nnScaler` parses every op as
    native `IRDimops` and never duplicates cross-stage `cos`/`sin` inputs under Pipeline
    Parallelism (`graph.staging`).
    """
    cos_2 = cos.unsqueeze(-1).expand(*cos.shape, 2).flatten(-2).unsqueeze(unsqueeze_dim)
    sin_2 = sin.unsqueeze(-1).expand(*sin.shape, 2).flatten(-2).unsqueeze(unsqueeze_dim)
    rope_dim = cos_2.shape[-1]
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    rope_f = rope.float()
    r1 = rope_f[..., 0::2]
    r2 = rope_f[..., 1::2]
    rot_half = torch.stack((-r2, r1), dim=-1).flatten(-2)
    rotated = ((rope_f * cos_2) + (rot_half * sin_2)).to(x.dtype)
    return torch.cat((nope, rotated), dim=-1)


# ============================================================================
# 0. Fused mHC Sinkhorn-Knopp Doubly-Stochastic Projection
# ============================================================================

def deepseek_v4_sinkhorn(
    comb_logits: torch.Tensor,
    hc_eps: float = 1e-6,
    hc_sinkhorn_iters: int = 20,
) -> torch.Tensor:
    """Fused Sinkhorn-Knopp doubly-stochastic projection `[B, S, hc, hc] -> [B, S, hc, hc]`.

    Collapses `6 * hc_sinkhorn_iters` unrolled IR ops per HyperConnection into a single
    differentiable `IRDimops` node (~120x smaller IR and generated code on 61L V4-Pro).
    """
    comb = torch.softmax(comb_logits, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return comb


def deepseek_v4_sinkhorn_fake(
    comb_logits: torch.Tensor,
    hc_eps: float = 1e-6,
    hc_sinkhorn_iters: int = 20,
) -> torch.Tensor:
    req_grad = torch.is_grad_enabled() and comb_logits.requires_grad
    return comb_logits.new_empty(comb_logits.shape, dtype=comb_logits.dtype, requires_grad=req_grad)


def v4_sinkhorn_anno(*args: Any, **kwargs: Any) -> str:
    return "b s h1^ h2^ -> b s h1^ h2^"


# ============================================================================
# 1. Head-Parallel Shared-KV Attention with Per-Head Learnable Sinks
# ============================================================================

def deepseek_v4_sink_attn(
    query: torch.Tensor,
    kv: torch.Tensor,
    sinks: torch.Tensor,
    attention_mask: torch.Tensor,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Compute DeepSeek-V4 shared-KV (`K == V`) attention with per-head `sinks` -> `[B, H, S, D]`."""
    attn_weights = torch.matmul(query, kv.transpose(2, 3)) * scaling
    attn_weights = attn_weights + attention_mask
    sinks_exp = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], 1)
    combined_logits = torch.cat((attn_weights, sinks_exp), dim=-1)
    combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
    probs = F.softmax(combined_logits, dim=-1, dtype=combined_logits.dtype)
    scores = probs[..., :-1]
    attn_probs = F.dropout(scores, p=dropout_p, training=training).to(kv.dtype)
    return torch.matmul(attn_probs, kv)


def deepseek_v4_sink_attn_fake(
    query: torch.Tensor,
    kv: torch.Tensor,
    sinks: torch.Tensor,
    attention_mask: torch.Tensor,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    req_grad = torch.is_grad_enabled() and (
        query.requires_grad or kv.requires_grad or sinks.requires_grad or attention_mask.requires_grad
    )
    return query.new_empty(query.shape, dtype=kv.dtype, requires_grad=req_grad)


def v4_sink_attn_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 4:
        raise ValueError(f"deepseek_v4_sink_attn expects 4 tensor inputs, got {len(args)}")
    query, kv, sinks, attention_mask = args[:4]
    if not isinstance(query, IRTensor) or len(query.shape) != 4:
        raise ValueError(f"Expected 4D query [B, H, S, D], got {query}")
    if not isinstance(kv, IRTensor) or len(kv.shape) != 4:
        raise ValueError(f"Expected 4D kv [B, 1, S_kv, D], got {kv}")
    if not isinstance(sinks, IRTensor) or len(sinks.shape) != 1:
        raise ValueError(f"Expected 1D sinks [H], got {sinks}")
    if not isinstance(attention_mask, IRTensor) or len(attention_mask.shape) != 4:
        raise ValueError(f"Expected 4D attention_mask [B_m, 1, S, S_kv], got {attention_mask}")
    b_dim = query.shape[0]
    mask_b = "1^" if attention_mask.shape[0] == 1 and b_dim != 1 else "b"
    return f"b h s^ d^, b 1^ skv^ d^, h, {mask_b} 1^ s^ skv^ -> b h s^ d^"


# ============================================================================
# 2. Group-Parallel Low-Rank Output Projection (`self_attn.o_a_proj`)
# ============================================================================

def deepseek_v4_grouped_linear(
    attn_out_bshd: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Block-diagonal grouped output projection `[B, S, H, D] x [G * R, (H // G) * D] -> [B, S, G * R]`."""
    in_per_g = weight.shape[1]
    n_groups = (attn_out_bshd.shape[2] * attn_out_bshd.shape[3]) // in_per_g
    input_shape = attn_out_bshd.shape[:2]
    w = weight.view(n_groups, -1, in_per_g).transpose(1, 2)
    x = attn_out_bshd.reshape(-1, n_groups, in_per_g).transpose(0, 1)
    y = torch.bmm(x, w).transpose(0, 1)
    return y.reshape(*input_shape, -1)


def deepseek_v4_grouped_linear_fake(
    attn_out_bshd: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    req_grad = torch.is_grad_enabled() and (attn_out_bshd.requires_grad or weight.requires_grad)
    out_dtype = torch.promote_types(attn_out_bshd.dtype, weight.dtype)
    return attn_out_bshd.new_empty(
        (*attn_out_bshd.shape[:2], weight.shape[0]),
        dtype=out_dtype,
        requires_grad=req_grad,
    )


def v4_grouped_linear_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) != 2:
        raise ValueError(f"deepseek_v4_grouped_linear expects 2 tensor inputs, got {len(args)}")
    attn_out_bshd, weight = args[0], args[1]
    if not isinstance(attn_out_bshd, IRTensor) or len(attn_out_bshd.shape) != 4:
        raise ValueError(f"Expected 4D attn_out_bshd [B, S, H, D], got {attn_out_bshd}")
    if not isinstance(weight, IRTensor) or len(weight.shape) != 2:
        raise ValueError(f"Expected 2D weight [G*R, in_per_g], got {weight}")
    in_per_g = int(weight.shape[1])
    h = int(attn_out_bshd.shape[2])
    d = int(attn_out_bshd.shape[3])
    n_groups = (h * d) // in_per_g
    h_per_g = h // n_groups
    o_lora_rank = int(weight.shape[0]) // n_groups
    return f"b s (g {h_per_g}^) {d}^, (g {o_lora_rank}^) {in_per_g}^ -> b s (g {o_lora_rank}^)"


# ============================================================================
# 3. HCA Causal Block Bias (`@torch.no_grad()`)
# ============================================================================

@torch.no_grad()
def deepseek_v4_hca_block_bias(
    compressed_kv: torch.Tensor,
    position_ids: torch.Tensor,
    compress_rate: int = 128,
) -> torch.Tensor:
    """Build HCA causal additive mask `[B, 1, S, W]` (`0.0` valid, `-inf` masked)."""
    batch = compressed_kv.shape[0]
    compressed_len = compressed_kv.shape[2]
    seq_len = position_ids.shape[1]
    entry_indices = torch.arange(compressed_len, device=compressed_kv.device)
    causal_threshold = (position_ids + 1) // compress_rate
    if causal_threshold.shape[0] == 1 and batch != 1:
        causal_threshold = causal_threshold.expand(batch, -1)
    block_bias = compressed_kv.new_zeros((batch, 1, seq_len, compressed_len))
    return block_bias.masked_fill(
        entry_indices.view(1, 1, 1, -1) >= causal_threshold.unsqueeze(1).unsqueeze(-1),
        float("-inf"),
    )


def deepseek_v4_hca_block_bias_fake(
    compressed_kv: torch.Tensor,
    position_ids: torch.Tensor,
    compress_rate: int = 128,
) -> torch.Tensor:
    return compressed_kv.new_zeros(
        (compressed_kv.shape[0], 1, position_ids.shape[1], compressed_kv.shape[2]),
        requires_grad=False,
    )


def v4_hca_block_bias_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 2:
        raise ValueError(f"deepseek_v4_hca_block_bias expects 2 tensor inputs, got {len(args)}")
    compressed_kv, position_ids = args[0], args[1]
    pos_b = "1^" if position_ids.shape[0] == 1 and compressed_kv.shape[0] != 1 else "b"
    return f"b 1^ w^ d^, {pos_b} s^ -> b 1^ s^ w^"


# ============================================================================
# 4. CSA Lightning-Indexer Sparse Block Bias (`@torch.no_grad()`)
# ============================================================================

@torch.no_grad()
def deepseek_v4_csa_block_bias(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    position_ids: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    idx_kv_proj_w: torch.Tensor,
    idx_gate_proj_w: torch.Tensor,
    idx_pos_bias: torch.Tensor,
    idx_kv_norm_w: torch.Tensor,
    idx_q_b_proj_w: torch.Tensor,
    idx_weights_proj_w: torch.Tensor,
    compress_rate: int = 4,
    index_n_heads: int = 64,
    index_head_dim: int = 128,
    index_topk: int = 512,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Compute CSA Lightning-Indexer top-k sparse block bias `[B, 1, S, W]` (`0.0` selected, `-inf` masked)."""
    batch, seq_len, _ = hidden_states.shape
    kv = F.linear(hidden_states, idx_kv_proj_w)
    gate = F.linear(hidden_states, idx_gate_proj_w)

    usable = (kv.shape[1] // compress_rate) * compress_rate
    chunk_kv = kv[:, :usable]
    chunk_gate = gate[:, :usable]

    if chunk_kv.shape[1] > 0:
        n_windows = chunk_kv.shape[1] // compress_rate
        chunk_kv = chunk_kv.view(batch, n_windows, compress_rate, -1)
        chunk_gate = chunk_gate.view(batch, n_windows, compress_rate, -1) + idx_pos_bias

        new_kv = chunk_kv.new_zeros((batch, n_windows, 2 * compress_rate, index_head_dim))
        new_gate = chunk_gate.new_full((batch, n_windows, 2 * compress_rate, index_head_dim), float("-inf"))
        new_kv[:, :, compress_rate:] = chunk_kv[..., index_head_dim:]
        new_gate[:, :, compress_rate:] = chunk_gate[..., index_head_dim:]
        if n_windows > 1:
            new_kv[:, 1:, :compress_rate] = chunk_kv[:, :-1, :, :index_head_dim]
            new_gate[:, 1:, :compress_rate] = chunk_gate[:, :-1, :, :index_head_dim]

        c_raw = (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)
        c_fp32 = c_raw.to(torch.float32)
        c_var = c_fp32.pow(2).mean(-1, keepdim=True)
        compressed = (idx_kv_norm_w * (c_fp32 * torch.rsqrt(c_var + rms_norm_eps))).to(c_raw.dtype)
        compressed = apply_v4_interleaved_rope(compressed.unsqueeze(1), cos_w, sin_w).squeeze(1)
    else:
        compressed = chunk_kv.new_zeros((batch, 0, index_head_dim))

    q = F.linear(q_residual, idx_q_b_proj_w).view(batch, seq_len, index_n_heads, index_head_dim).transpose(1, 2)
    q = apply_v4_interleaved_rope(q, cos_q, sin_q).transpose(1, 2)

    scores = torch.matmul(q.float(), compressed.transpose(-1, -2).float().unsqueeze(1))
    scores = F.relu(scores) * (index_head_dim**-0.5)
    weights = F.linear(hidden_states, idx_weights_proj_w).float() * (index_n_heads**-0.5)
    index_scores = (scores * weights.unsqueeze(-1)).sum(dim=2)

    compressed_len = compressed.shape[1]
    top_k = min(index_topk, compressed_len)
    if compressed_len > 0:
        causal_threshold = (position_ids + 1) // compress_rate
        entry_indices = torch.arange(compressed_len, device=index_scores.device)
        future_mask = entry_indices.view(1, 1, -1) >= causal_threshold.unsqueeze(-1)
        index_scores = index_scores.masked_fill(future_mask, float("-inf"))
        top_k_indices = index_scores.topk(top_k, dim=-1).indices
        invalid = top_k_indices >= causal_threshold.unsqueeze(-1)
        top_k_indices = torch.where(invalid, torch.full_like(top_k_indices, -1), top_k_indices)
    else:
        top_k_indices = index_scores.topk(top_k, dim=-1).indices

    valid = top_k_indices >= 0
    safe_indices = torch.where(valid, top_k_indices, torch.full_like(top_k_indices, compressed_len))
    block_bias = hidden_states.new_full((batch, 1, seq_len, compressed_len + 1), float("-inf"))
    block_bias.scatter_(-1, safe_indices.unsqueeze(1), 0.0)
    return block_bias[..., :compressed_len]


def deepseek_v4_csa_block_bias_fake(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    position_ids: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    idx_kv_proj_w: torch.Tensor,
    idx_gate_proj_w: torch.Tensor,
    idx_pos_bias: torch.Tensor,
    idx_kv_norm_w: torch.Tensor,
    idx_q_b_proj_w: torch.Tensor,
    idx_weights_proj_w: torch.Tensor,
    compress_rate: int = 4,
    index_n_heads: int = 64,
    index_head_dim: int = 128,
    index_topk: int = 512,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    return hidden_states.new_zeros(
        (hidden_states.shape[0], 1, hidden_states.shape[1], cos_w.shape[1]),
        requires_grad=False,
    )


def v4_csa_block_bias_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 13:
        raise ValueError(f"deepseek_v4_csa_block_bias expects 13 tensor inputs, got {len(args)}")
    hidden_states, _, position_ids, _, _, cos_q, sin_q = args[:7]
    b = hidden_states.shape[0]
    pos_b = "1^" if position_ids.shape[0] == 1 and b != 1 else "b"
    cq_b = "1^" if cos_q.shape[0] == 1 and b != 1 else "b"
    sq_b = "1^" if sin_q.shape[0] == 1 and b != 1 else "b"
    return (
        f"b s^ hd^, b s^ ql^, {pos_b} s^, b w^ dr^, b w^ dr^, {cq_b} s^ dr^, {sq_b} s^ dr^, "
        f"d2^ hd^, d2^ hd^, cr^ d2^, di^, hdi^ ql^, hi^ hd^ -> b 1^ s^ w^"
    )


def register_v4_ops() -> dict[str, str]:
    """Idempotently register DeepSeek-V4 custom operators."""
    status: dict[str, str] = {}
    specs = (
        (deepseek_v4_sinkhorn, v4_sinkhorn_anno, deepseek_v4_sinkhorn_fake),
        (deepseek_v4_sink_attn, v4_sink_attn_anno, deepseek_v4_sink_attn_fake),
        (deepseek_v4_grouped_linear, v4_grouped_linear_anno, deepseek_v4_grouped_linear_fake),
        (deepseek_v4_hca_block_bias, v4_hca_block_bias_anno, deepseek_v4_hca_block_bias_fake),
        (deepseek_v4_csa_block_bias, v4_csa_block_bias_anno, deepseek_v4_csa_block_bias_fake),
    )
    for fn, anno, fake_fn in specs:
        sig = f"{fn.__module__}.{fn.__qualname__}"
        if sig in CustomizedOps.kOpMap:
            status[sig] = "already_registered"
            continue
        register_op(anno, fake_fn=fake_fn)(fn)
        status[sig] = "registered"
    return status
