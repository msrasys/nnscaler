# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom nnScaler operators for DeepSeek-V4.1-Flash (552B backbone + 196B Engram + ViT/Aligner).

Covers all V4.1-Flash architectural mechanisms:
  1. `deepseek_engram_ngram_hash`:
     `@torch.no_grad()` multi-head rolling-XOR prime-modulo N-gram hash generator (`[B, S] ->
     [B, S, n_engram_layers, (max_ngram_size - 1) * engram_n_heads]`), stopping lookback across
     image spans (`image_token_id`).
  2. `deepseek_engram_lookup`:
     Row-sharded conditional memory embedding lookup (`b s c^, V+ d^ -> b s c^ d^`) with
     `TransformRule` updating `[vocab_start_idx, vocab_end_idx)` per shard so 196B Engram tables
     partition across TP ranks (`vocab_parallel`) with exact `ReduceScatter`/`AllReduce` forward
     and zero-grad-safe backward.
  3. `deepseek_v41_hc_split_sinkhorn`:
     Differentiable Single-Pass mHC coefficient projection + Sinkhorn-Knopp doubly-stochastic
     normalization (`mixes [B, S, (2 + M) * M] -> (next_pre, post, comb)`), matching upstream
     `hc_split_sinkhorn_kernel` (`pre = sigmoid(...) + eps`, `post = 2 * sigmoid(...)`,
     `comb = softmax(..., -1) + eps` followed by column/row Sinkhorn iterations).
  4. `deepseek_v41_index_k`, `deepseek_v41_csa2_block_bias`,
     `deepseek_v41_csa2_candidate_source`, `deepseek_v41_csa2_candidate_index`:
     `@torch.no_grad()` Cross-Layer Shared-KV & Two-Level Candidate CSA2 Lightning Indexer ops.
  5. `deepseek_v41_topk_route_vl` & `deepseek_v41_embed_scatter`:
     Multimodal MoE routing bias switch (`noaux_tc_for_vl`) and differentiable ViT/Aligner image
     span + delimiter (`IMAGE`, `IMAGE_START`, `IMAGE_END`, `IMAGE_NEW_LINE`) scatter.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from nnscaler.graph.function.dimops import DimopSplit, TransformRule
from nnscaler.graph.parser.register import CustomizedOps, register_op
from nnscaler.ir.cten import IRObject, IRTensor

from examples.Deepseek.ops.v4_ops import apply_v4_interleaved_rope


def _unwrap_int(val: Any) -> int:
    while isinstance(val, IRObject):
        val = val.value
    return int(val)


# ============================================================================
# 1. Engram Conditional Memory Ops (N-gram Hash + Row-Sharded Lookup)
# ============================================================================

@torch.no_grad()
def deepseek_engram_ngram_hash(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    max_ngram_size: int = 4,
    pad_id: int = 2,
    image_token_id: int = 129264,
) -> torch.Tensor:
    """Compute multi-layer rolling-XOR N-gram hash IDs `[B, S, n_engram_layers, C]` (`torch.long`)."""
    bsz, seqlen = input_ids.shape
    compressed = token_map[input_ids.clamp(min=0, max=token_map.shape[0] - 1)].to(torch.long)
    if image_token_id >= 0:
        compressed = torch.where(
            input_ids == image_token_id,
            torch.full_like(compressed, -1),
            compressed,
        )

    alive = compressed != -1
    pad_tensor = torch.full_like(compressed, int(pad_id))
    tokens_by_shift: list[torch.Tensor] = [torch.where(alive, compressed, pad_tensor)]
    for shift in range(1, max_ngram_size):
        shifted = torch.full_like(compressed, -1)
        if seqlen > shift:
            shifted[:, shift:] = compressed[:, : seqlen - shift]
        alive = alive & (shifted != -1)
        tokens_by_shift.append(torch.where(alive, shifted, pad_tensor))

    n_layers = multipliers.shape[0]
    layer_hashes: list[torch.Tensor] = []
    for el in range(n_layers):
        rolling = tokens_by_shift[0] * multipliers[el, 0]
        ngram_parts: list[torch.Tensor] = []
        for idx in range(1, max_ngram_size):
            rolling = torch.bitwise_xor(rolling, tokens_by_shift[idx] * multipliers[el, idx])
            part = rolling.unsqueeze(-1) % primes[el, idx - 1].view(1, 1, -1)
            ngram_parts.append(part)
        hashes = torch.cat(ngram_parts, dim=-1) + offsets[el].view(1, 1, -1)
        layer_hashes.append(hashes)
    return torch.stack(layer_hashes, dim=2).to(torch.long)


def deepseek_engram_ngram_hash_fake(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    max_ngram_size: int = 4,
    pad_id: int = 2,
    image_token_id: int = 129264,
) -> torch.Tensor:
    bsz, seqlen = input_ids.shape
    n_layers, n_cols = offsets.shape
    return torch.zeros((bsz, seqlen, n_layers, n_cols), dtype=torch.long, device=input_ids.device)


def deepseek_engram_ngram_hash_anno(*args: Any, **kwargs: Any) -> str:
    return "b s, v^, el^ m^, el^ m1^ h^, el^ c^ -> b s el^ c^"


def deepseek_engram_lookup(
    hash_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_idx: int = 0,
    vocab_end_idx: int = 1024,
) -> torch.Tensor:
    """Row-sharded Engram embedding table lookup (`[B, S, C], [V_local, D] -> [B, S, C, D]`)."""
    expected_rows = vocab_end_idx - vocab_start_idx
    if weight.shape[0] != expected_rows:
        raise ValueError(
            f"Engram shard row mismatch: expected {expected_rows} rows for "
            f"[{vocab_start_idx}, {vocab_end_idx}), got {weight.shape[0]}"
        )
    in_range = (hash_ids >= vocab_start_idx) & (hash_ids < vocab_end_idx)
    local_ids = torch.where(in_range, hash_ids - vocab_start_idx, torch.zeros_like(hash_ids))
    gathered = F.embedding(local_ids, weight)
    return gathered * in_range.unsqueeze(-1).to(gathered.dtype)


def deepseek_engram_lookup_fake(
    hash_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_idx: int = 0,
    vocab_end_idx: int = 1024,
) -> torch.Tensor:
    bsz, seqlen, n_cols = hash_ids.shape
    return weight.new_empty(
        (bsz, seqlen, n_cols, weight.shape[1]),
        requires_grad=torch.is_grad_enabled() and weight.requires_grad,
    )


def deepseek_engram_lookup_anno(*args: Any, **kwargs: Any) -> str:
    return "b s c^, V+ d^ -> b s c^ d^"


def build_engram_vocab_transform_rule() -> TransformRule:
    itransform = [DimopSplit.R(), DimopSplit.D(0)]
    otransform = [DimopSplit.V()]

    def modifier(kwargs: dict[str, Any], idx: int, dim: int, num: int, pos: int) -> dict[str, Any]:
        updated = dict(kwargs)
        start = _unwrap_int(updated["vocab_start_idx"])
        end = _unwrap_int(updated["vocab_end_idx"])
        total = end - start
        if total % num != 0:
            raise ValueError(f"Cannot partition {total} Engram rows evenly across {num} TP ranks")
        per_rank = total // num
        updated["vocab_start_idx"] = start + per_rank * pos
        updated["vocab_end_idx"] = start + per_rank * (pos + 1)
        return updated

    return TransformRule(itransform, otransform, modifier)


# ============================================================================
# 2. Single-Pass mHC Split + Sinkhorn-Knopp Projection
# ============================================================================

def deepseek_v41_hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    num_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-Pass mHC split + Sinkhorn-Knopp (`mixes -> (next_pre, post, comb)` in fp32)."""
    m = int(hc_mult)
    logits = mixes.float()
    scale = hc_scale.float()
    base = hc_base.float()

    pre_raw = logits[..., :m] * scale[0] + base[:m]
    post_raw = logits[..., m : 2 * m] * scale[1] + base[m : 2 * m]
    comb_raw = logits[..., 2 * m :] * scale[2] + base[2 * m :]

    pre = torch.sigmoid(pre_raw) + eps
    post = 2.0 * torch.sigmoid(post_raw)
    comb = comb_raw.view(*logits.shape[:-1], m, m).softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(0, int(num_iters) - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def deepseek_v41_hc_split_sinkhorn_fake(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    num_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seqlen, _ = mixes.shape
    m = int(hc_mult)
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (mixes, hc_scale, hc_base)
    )
    pre = mixes.new_empty((bsz, seqlen, m), dtype=torch.float32, requires_grad=need_grad)
    post = mixes.new_empty((bsz, seqlen, m), dtype=torch.float32, requires_grad=need_grad)
    comb = mixes.new_empty((bsz, seqlen, m, m), dtype=torch.float32, requires_grad=need_grad)
    return pre, post, comb


def deepseek_v41_hc_split_sinkhorn_anno(*args: Any, **kwargs: Any) -> str:
    hc_mult = _unwrap_int(args[3] if len(args) >= 4 else kwargs.get("hc_mult", 4))
    return f"b s mix^, s3^, mix^ -> b s {hc_mult}^, b s {hc_mult}^, b s {hc_mult}^ {hc_mult}^"


# ============================================================================
# 3. Cross-Layer Shared-KV & Two-Level Candidate CSA2 Lightning Indexer Ops
# ============================================================================

def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * normed).to(x.dtype)


@torch.no_grad()
def deepseek_v41_index_k(
    latent: torch.Tensor,
    wk_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_comp: torch.Tensor,
    sin_comp: torch.Tensor,
    rms_norm_eps: float = 1e-20,
) -> torch.Tensor:
    """Compute `@torch.no_grad()` compressed index keys `[B, W, index_head_dim]` from pre-RoPE latent."""
    k = F.linear(latent.to(wk_weight.dtype), wk_weight)
    k = _rms_norm_fp32(k, k_norm_weight, rms_norm_eps)
    k = apply_v4_interleaved_rope(k.unsqueeze(1), cos_comp, sin_comp).squeeze(1)
    return k


def deepseek_v41_index_k_fake(
    latent: torch.Tensor,
    wk_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_comp: torch.Tensor,
    sin_comp: torch.Tensor,
    rms_norm_eps: float = 1e-20,
) -> torch.Tensor:
    bsz, n_windows, _ = latent.shape
    return latent.new_empty((bsz, n_windows, wk_weight.shape[0]), dtype=wk_weight.dtype)


def deepseek_v41_index_k_anno(*args: Any, **kwargs: Any) -> str:
    b = args[0].shape[0]
    cw_b = "1^" if args[3].shape[0] == 1 and b != 1 else "b"
    sw_b = "1^" if args[4].shape[0] == 1 and b != 1 else "b"
    return f"b w^ d^, id^ d^, id^, {cw_b} w^ rd2^, {sw_b} w^ rd2^ -> b w^ id^"


def _compute_v41_index_score_and_lens(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int,
    index_n_heads: int,
    index_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, q_len, _ = hidden_states.shape
    n_windows = index_k.shape[1]
    q = F.linear(q_residual.to(wq_b_weight.dtype), wq_b_weight).view(
        bsz, q_len, index_n_heads, index_head_dim
    )
    q = apply_v4_interleaved_rope(q.transpose(1, 2), cos_q, sin_q).transpose(1, 2)
    scale = (index_head_dim ** -0.5) * (index_n_heads ** -0.5)
    weights = F.linear(hidden_states.to(weights_proj_weight.dtype), weights_proj_weight).float() * scale
    raw_scores = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
    index_score = (F.relu(raw_scores) * weights.unsqueeze(-1)).sum(dim=2)

    compress_lens = (torch.arange(1, q_len + 1, device=hidden_states.device) // compress_ratio).view(
        1, q_len, 1
    )
    win_ids = torch.arange(n_windows, device=hidden_states.device).view(1, 1, n_windows)
    index_score = index_score.masked_fill(win_ids >= compress_lens, float("-inf"))
    return index_score, compress_lens


def _scores_to_block_bias(
    index_score: torch.Tensor,
    compress_lens: torch.Tensor,
    index_topk: int,
) -> torch.Tensor:
    bsz, q_len, n_windows = index_score.shape
    if n_windows == 0:
        return index_score.new_zeros((bsz, 1, q_len, 0), dtype=torch.float32)
    k_keep = min(int(index_topk), n_windows)
    topk_idx = torch.topk(index_score, k=k_keep, dim=-1, sorted=False).indices
    valid_pick = topk_idx < compress_lens
    bias = index_score.new_full((bsz, q_len, n_windows), float("-inf"), dtype=torch.float32)
    src = torch.where(valid_pick, torch.zeros_like(topk_idx, dtype=torch.float32), torch.full_like(topk_idx, float("-inf"), dtype=torch.float32))
    bias.scatter_(-1, topk_idx, src)
    return bias.unsqueeze(1)


def _select_v41_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    pad_len = (-width) % block_size
    scores = F.pad(logits, (0, pad_len), value=float("-inf")) if pad_len > 0 else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    block_ids = torch.arange(num_blocks, device=logits.device).view(1, 1, num_blocks)
    scores = scores.masked_fill((compress_lens > 0) & (block_ids == last), float("inf"))
    top = scores.topk(min(int(topk_blocks), num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


@torch.no_grad()
def deepseek_v41_csa2_block_bias(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 2,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
) -> torch.Tensor:
    """Level-1 / unconstrained CSA2 sparse block-bias `[B, 1, S, W]` (layers < candidate_source)."""
    index_score, compress_lens = _compute_v41_index_score_and_lens(
        hidden_states,
        q_residual,
        index_k,
        cos_q,
        sin_q,
        wq_b_weight,
        weights_proj_weight,
        compress_ratio=compress_ratio,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
    )
    return _scores_to_block_bias(index_score, compress_lens, index_topk)


def deepseek_v41_csa2_block_bias_fake(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 2,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (hidden_states.shape[0], 1, hidden_states.shape[1], index_k.shape[1]),
        dtype=torch.float32,
    )


def deepseek_v41_csa2_block_bias_anno(*args: Any, **kwargs: Any) -> str:
    b = args[0].shape[0]
    cq_b = "1^" if args[3].shape[0] == 1 and b != 1 else "b"
    sq_b = "1^" if args[4].shape[0] == 1 and b != 1 else "b"
    return f"b s^ h^, b s^ qr^, b w^ id^, {cq_b} s^ rd2^, {sq_b} s^ rd2^, qh^ qr^, nh^ h^ -> b 1^ s^ w^"


@torch.no_grad()
def deepseek_v41_csa2_candidate_source(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 1,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
    candidate_topk_blocks: int = 2048,
    candidate_block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Candidate-source CSA2 op returning `(block_bias [B, 1, S, W], candidates [B, S, W] bool)`."""
    index_score, compress_lens = _compute_v41_index_score_and_lens(
        hidden_states,
        q_residual,
        index_k,
        cos_q,
        sin_q,
        wq_b_weight,
        weights_proj_weight,
        compress_ratio=compress_ratio,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
    )
    candidates = _select_v41_candidate_blocks(
        index_score,
        compress_lens,
        topk_blocks=candidate_topk_blocks,
        block_size=candidate_block_size,
    )
    block_bias = _scores_to_block_bias(index_score, compress_lens, index_topk)
    return block_bias, candidates


def deepseek_v41_csa2_candidate_source_fake(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 1,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
    candidate_topk_blocks: int = 2048,
    candidate_block_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, q_len = hidden_states.shape[:2]
    n_windows = index_k.shape[1]
    bias = hidden_states.new_empty((bsz, 1, q_len, n_windows), dtype=torch.float32)
    candidates = torch.zeros((bsz, q_len, n_windows), dtype=torch.bool, device=hidden_states.device)
    return bias, candidates


def deepseek_v41_csa2_candidate_source_anno(*args: Any, **kwargs: Any) -> str:
    b = args[0].shape[0]
    cq_b = "1^" if args[3].shape[0] == 1 and b != 1 else "b"
    sq_b = "1^" if args[4].shape[0] == 1 and b != 1 else "b"
    return f"b s^ h^, b s^ qr^, b w^ id^, {cq_b} s^ rd2^, {sq_b} s^ rd2^, qh^ qr^, nh^ h^ -> b 1^ s^ w^, b s^ w^"


@torch.no_grad()
def deepseek_v41_csa2_candidate_index(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    candidates: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 1,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
) -> torch.Tensor:
    """Level-2 CSA2 indexer scoring only within `candidates` from `candidate_source_layer`."""
    index_score, compress_lens = _compute_v41_index_score_and_lens(
        hidden_states,
        q_residual,
        index_k,
        cos_q,
        sin_q,
        wq_b_weight,
        weights_proj_weight,
        compress_ratio=compress_ratio,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
    )
    index_score = index_score.masked_fill(~candidates, float("-inf"))
    return _scores_to_block_bias(index_score, compress_lens, index_topk)


def deepseek_v41_csa2_candidate_index_fake(
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    index_k: torch.Tensor,
    candidates: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    wq_b_weight: torch.Tensor,
    weights_proj_weight: torch.Tensor,
    compress_ratio: int = 1,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 512,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (hidden_states.shape[0], 1, hidden_states.shape[1], index_k.shape[1]),
        dtype=torch.float32,
    )


def deepseek_v41_csa2_candidate_index_anno(*args: Any, **kwargs: Any) -> str:
    b = args[0].shape[0]
    cq_b = "1^" if args[4].shape[0] == 1 and b != 1 else "b"
    sq_b = "1^" if args[5].shape[0] == 1 and b != 1 else "b"
    return f"b s^ h^, b s^ qr^, b w^ id^, b s^ w^, {cq_b} s^ rd2^, {sq_b} s^ rd2^, qh^ qr^, nh^ h^ -> b 1^ s^ w^"


# ============================================================================
# 4. Engram Signed-Sqrt Gate, Text/VL Routers (`noaux_tc_for_vl`), & Image Scatter
# ============================================================================

def deepseek_v41_signed_sqrt_gate(
    dot: torch.Tensor,
    clamp_value: float = 1e-6,
) -> torch.Tensor:
    """Pointwise Engram signed-sqrt gate `sigmoid(copysign(sqrt(clamp_min(|dot|, eps)), dot))`."""
    mag = torch.clamp(dot.abs(), min=float(clamp_value)).sqrt()
    return torch.sigmoid(torch.copysign(mag, dot))


def deepseek_v41_signed_sqrt_gate_fake(
    dot: torch.Tensor,
    clamp_value: float = 1e-6,
) -> torch.Tensor:
    return torch.empty_like(dot, requires_grad=torch.is_grad_enabled() and dot.requires_grad)


def deepseek_v41_signed_sqrt_gate_anno(*args: Any, **kwargs: Any) -> str:
    return "b s m^ -> b s m^"


def _apply_v41_score_fn(logits: torch.Tensor, scoring_func: str) -> torch.Tensor:
    if scoring_func == "sqrtsoftplus":
        return F.softplus(logits).sqrt()
    if scoring_func == "sigmoid":
        return logits.sigmoid()
    if scoring_func == "softmax":
        return logits.softmax(dim=-1)
    from transformers.activations import ACT2FN

    if scoring_func in ACT2FN:
        return ACT2FN[scoring_func](logits)
    raise ValueError(f"Unsupported scoring_func={scoring_func!r}")


def deepseek_v41_topk_route(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    gate_temp: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1 text-only `Gate` in fp32 with `gate_temp` and `sqrtsoftplus`."""
    logits = F.linear(hidden_states.float(), router_weight.float()) / float(gate_temp)
    scores = _apply_v41_score_fn(logits, scoring_func)
    indices = torch.topk(
        scores + e_score_correction_bias.float().unsqueeze(0),
        k=top_k,
        dim=-1,
        sorted=False,
    ).indices
    weights = scores.gather(1, indices)
    if norm_topk_prob and top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * float(routed_scaling_factor), indices


def deepseek_v41_topk_route_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = 6,
    gate_temp: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = hidden_states.new_empty(
        (hidden_states.shape[0], top_k),
        dtype=torch.float32,
        requires_grad=torch.is_grad_enabled() and (hidden_states.requires_grad or router_weight.requires_grad),
    )
    indices = torch.zeros((hidden_states.shape[0], top_k), dtype=torch.long, device=hidden_states.device)
    return weights, indices


def deepseek_v41_topk_route_anno(*args: Any, **kwargs: Any) -> str:
    top_k = _unwrap_int(args[3] if len(args) >= 4 else kwargs.get("top_k", 6))
    return f"n h^, e^ h^, e^ -> n {top_k}^, n {top_k}^"


def deepseek_v41_topk_route_vl(
    hidden_states: torch.Tensor,
    image_mask: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    e_score_correction_bias_vl: torch.Tensor,
    top_k: int = 6,
    gate_temp: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1 `Gate` with separate `bias_vl` for tokens inside image spans."""
    logits = F.linear(hidden_states.float(), router_weight.float()) / float(gate_temp)
    scores = _apply_v41_score_fn(logits, scoring_func)
    bias = torch.where(
        image_mask.unsqueeze(-1).bool(),
        e_score_correction_bias_vl.float().unsqueeze(0),
        e_score_correction_bias.float().unsqueeze(0),
    )
    indices = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    if norm_topk_prob and top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * float(routed_scaling_factor), indices


def deepseek_v41_topk_route_vl_fake(
    hidden_states: torch.Tensor,
    image_mask: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    e_score_correction_bias_vl: torch.Tensor,
    top_k: int = 6,
    gate_temp: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = hidden_states.new_empty(
        (hidden_states.shape[0], top_k),
        dtype=torch.float32,
        requires_grad=torch.is_grad_enabled() and (hidden_states.requires_grad or router_weight.requires_grad),
    )
    indices = torch.zeros((hidden_states.shape[0], top_k), dtype=torch.long, device=hidden_states.device)
    return weights, indices


def deepseek_v41_topk_route_vl_anno(*args: Any, **kwargs: Any) -> str:
    top_k = _unwrap_int(args[5] if len(args) >= 6 else kwargs.get("top_k", 6))
    return f"n h^, n, e^ h^, e^, e^ -> n {top_k}^, n {top_k}^"


def deepseek_v41_embed_scatter(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    image_start: torch.Tensor,
    image_end: torch.Tensor,
    image_newline: torch.Tensor,
    token_types: torch.Tensor,
) -> torch.Tensor:
    """Scatter ViT/Aligner features (`0`) and learned delimiters (`1, 2, 3`) into `inputs_embeds`."""
    dtype = inputs_embeds.dtype
    flat_embeds = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
    flat_types = token_types.reshape(-1)

    anchor = (
        vision_embeds[:0].sum()
        + image_start[:0].sum()
        + image_end[:0].sum()
        + image_newline[:0].sum()
    ).to(dtype)

    out = flat_embeds.clone() + anchor
    img_mask = flat_types == 0
    num_img = int(img_mask.sum().item())
    if num_img > 0:
        if num_img > vision_embeds.shape[0]:
            raise ValueError(
                f"token_types requests {num_img} IMAGE slots, but vision_embeds has {vision_embeds.shape[0]}"
            )
        out = out.masked_scatter(img_mask.unsqueeze(-1), vision_embeds[:num_img].to(dtype))

    for code, delim in ((1, image_start), (2, image_end), (3, image_newline)):
        d_mask = flat_types == code
        if bool(d_mask.any().item()):
            out = torch.where(d_mask.unsqueeze(-1), delim.to(dtype).unsqueeze(0), out)
    return out.view_as(inputs_embeds)


def deepseek_v41_embed_scatter_fake(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    image_start: torch.Tensor,
    image_end: torch.Tensor,
    image_newline: torch.Tensor,
    token_types: torch.Tensor,
) -> torch.Tensor:
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (inputs_embeds, vision_embeds, image_start, image_end, image_newline)
    )
    return torch.empty_like(inputs_embeds, requires_grad=need_grad)


def deepseek_v41_embed_scatter_anno(*args: Any, **kwargs: Any) -> str:
    return "b^ s^ d, p^ d, d, d, d, b^ s^ -> b^ s^ d"


@torch.no_grad()
def deepseek_v41_sliding_mask(
    ref_tensor: torch.Tensor,
    window_size: int = 128,
) -> torch.Tensor:
    """Build `[B, 1, S, S]` causal sliding-window additive mask (`0.0` valid, `-inf` masked)."""
    bsz, seq_len = ref_tensor.shape[:2]
    pos = torch.arange(seq_len, device=ref_tensor.device)
    q_idx = pos.unsqueeze(1)
    k_idx = pos.unsqueeze(0)
    valid = (k_idx <= q_idx) & ((q_idx - k_idx) < int(window_size))
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32, device=ref_tensor.device)
    mask = mask.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
    return mask.expand(bsz, 1, seq_len, seq_len).contiguous()


def deepseek_v41_sliding_mask_fake(
    ref_tensor: torch.Tensor,
    window_size: int = 128,
) -> torch.Tensor:
    bsz, seq_len = ref_tensor.shape[:2]
    return torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=ref_tensor.device)


def deepseek_v41_sliding_mask_anno(*args: Any, **kwargs: Any) -> str:
    if len(args[0].shape) == 4:
        return "b s^ m^ d^ -> b 1^ s^ s^"
    return "b s^ d^ -> b 1^ s^ s^"


def register_v41_ops() -> dict[str, str]:
    """Idempotently register all DeepSeek-V4.1-Flash custom operators."""
    status: dict[str, str] = {}
    specs = (
        (deepseek_engram_ngram_hash, deepseek_engram_ngram_hash_anno, deepseek_engram_ngram_hash_fake, None),
        (
            deepseek_engram_lookup,
            deepseek_engram_lookup_anno,
            deepseek_engram_lookup_fake,
            (build_engram_vocab_transform_rule(),),
        ),
        (
            deepseek_v41_hc_split_sinkhorn,
            deepseek_v41_hc_split_sinkhorn_anno,
            deepseek_v41_hc_split_sinkhorn_fake,
            None,
        ),
        (deepseek_v41_index_k, deepseek_v41_index_k_anno, deepseek_v41_index_k_fake, None),
        (
            deepseek_v41_csa2_block_bias,
            deepseek_v41_csa2_block_bias_anno,
            deepseek_v41_csa2_block_bias_fake,
            None,
        ),
        (
            deepseek_v41_csa2_candidate_source,
            deepseek_v41_csa2_candidate_source_anno,
            deepseek_v41_csa2_candidate_source_fake,
            None,
        ),
        (
            deepseek_v41_csa2_candidate_index,
            deepseek_v41_csa2_candidate_index_anno,
            deepseek_v41_csa2_candidate_index_fake,
            None,
        ),
        (
            deepseek_v41_signed_sqrt_gate,
            deepseek_v41_signed_sqrt_gate_anno,
            deepseek_v41_signed_sqrt_gate_fake,
            None,
        ),
        (
            deepseek_v41_topk_route,
            deepseek_v41_topk_route_anno,
            deepseek_v41_topk_route_fake,
            None,
        ),
        (
            deepseek_v41_topk_route_vl,
            deepseek_v41_topk_route_vl_anno,
            deepseek_v41_topk_route_vl_fake,
            None,
        ),
        (
            deepseek_v41_embed_scatter,
            deepseek_v41_embed_scatter_anno,
            deepseek_v41_embed_scatter_fake,
            None,
        ),
        (
            deepseek_v41_sliding_mask,
            deepseek_v41_sliding_mask_anno,
            deepseek_v41_sliding_mask_fake,
            None,
        ),
    )
    for fn, anno, fake_fn, rules in specs:
        sig = f"{fn.__module__}.{fn.__qualname__}"
        if sig in CustomizedOps.kOpMap:
            status[sig] = "already_registered"
            continue
        register_op(anno, transform_rules=rules, fake_fn=fake_fn)(fn)
        status[sig] = "registered"
    return status
