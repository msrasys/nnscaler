# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""HuggingFace-compatible PyTorch reference model for DeepSeek-V4.1-Flash (748B total:
552B backbone + 196B Engram conditional memory + ViT/Aligner multimodal vision tower).

Implements the exact architecture and equations of `deepseek-ai/DeepSeek-V4.1-Flash`:
  - Multi-layer Engram conditional memory (`NgramHashState` + `EngramEmbedding` + per-stream
    RMS-normalized signed-sqrt gated residual write);
  - Single-Pass mHC (`hc_mixes` + `hc_split_sinkhorn` where each sublayer produces `next_pre`
    for the *following* sublayer);
  - Cross-Layer Shared-KV & Two-Level Candidate CSA2 (`Compressor` at `kv_source_layer_ids`,
    `Indexer` at `index_source_layer_ids`, block-level candidate selection at
    `candidate_source_layer_id`, Sink-Attention + inverse RoPE + grouped `wo_a` + `wo_b`);
  - Clamped SwiGLU Sparse MoE (`swiglu_limit=10.0`) with `sqrtsoftplus` TopK routing and
    optional multimodal `bias_vl` (`noaux_tc_for_vl`);
  - DeepSeek ViT (2D RoPE bidirectional attention + SwiGLU MLP) + spatial-unfold `Aligner` +
    learned `image_start` / `image_end` / `image_newline` span delimiters.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeModelOutputWithPast


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    step = 5
    while step * step <= n:
        if n % step == 0 or n % (step + 2) == 0:
            return False
        step += 6
    return True


def _next_prime(start: int, used: set[int]) -> int:
    cand = max(2, int(start))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while cand in used or not _is_prime(cand):
        cand += 1 if cand == 2 else 2
    used.add(cand)
    return cand


class DeepseekV41FlashConfig(PretrainedConfig):
    model_type = "deepseek_v41_flash"

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_groups: int = 8,
        swiglu_limit: float = 10.0,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        compress_rope_theta: float = 160000.0,
        rope_factor: float = 16.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        original_max_position_embeddings: int = 65536,
        max_position_embeddings: int = 131072,
        n_routed_experts: int = 384,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 6,
        scoring_func: str = "sqrtsoftplus",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.5,
        gate_temp: float = 1.0,
        sliding_window: int = 128,
        compress_ratios: list[int] | None = None,
        kv_source_layer_ids: list[int] | None = None,
        index_source_layer_ids: list[int] | None = None,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_source_layer_id: int = 20,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        engram_layer_ids: list[int] | None = None,
        engram_num_embeddings: list[int] | None = None,
        engram_max_ngram_size: int = 4,
        engram_vocab_size: int = 16000000,
        engram_n_heads: int = 8,
        engram_head_dim: int = 256,
        engram_pad_token_id: int = 2,
        engram_pad_id: int | None = None,
        engram_compressed_vocab_size: int = 99092,
        engram_row_align: int = 64,
        image_token_id: int = 129264,
        vision_enabled: bool = False,
        vision_hidden_size: int = 1024,
        vision_num_layers: int = 32,
        vision_num_heads: int = 16,
        vision_intermediate_size: int = 2816,
        vision_patch_size: int = 14,
        vision_rope_theta: float = 10000.0,
        vision_downsample_ratio: int = 3,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.o_groups = o_groups
        self.swiglu_limit = swiglu_limit
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.compress_rope_theta = compress_rope_theta
        self.rope_factor = rope_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.original_max_position_embeddings = original_max_position_embeddings
        self.max_position_embeddings = max_position_embeddings
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.gate_temp = gate_temp
        self.sliding_window = sliding_window

        if compress_ratios is None:
            default_ratios = [0, 0] + [2] * 18 + [1] * 20
            if num_hidden_layers <= len(default_ratios):
                compress_ratios = default_ratios[:num_hidden_layers]
            else:
                compress_ratios = default_ratios + [1] * (num_hidden_layers - len(default_ratios))
        self.compress_ratios = list(compress_ratios)
        self.kv_source_layer_ids = (
            [2, 8, 14, 20] if kv_source_layer_ids is None else list(kv_source_layer_ids)
        )
        self.index_source_layer_ids = (
            [2, 8, 14, 20, 24, 28, 32, 36]
            if index_source_layer_ids is None
            else list(index_source_layer_ids)
        )
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.candidate_source_layer_id = candidate_source_layer_id
        self.candidate_topk_blocks = candidate_topk_blocks
        self.candidate_block_size = candidate_block_size

        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps

        self.engram_layer_ids = [1, 14] if engram_layer_ids is None else list(engram_layer_ids)
        self.engram_num_embeddings = [] if engram_num_embeddings is None else list(engram_num_embeddings)
        self.engram_max_ngram_size = engram_max_ngram_size
        self.engram_vocab_size = engram_vocab_size
        self.engram_n_heads = engram_n_heads
        self.engram_head_dim = engram_head_dim
        self.engram_pad_token_id = engram_pad_token_id if engram_pad_id is None else int(engram_pad_id)
        self.engram_compressed_vocab_size = engram_compressed_vocab_size
        self.engram_row_align = engram_row_align

        self.image_token_id = image_token_id
        self.vision_enabled = vision_enabled
        self.vision_hidden_size = vision_hidden_size
        self.vision_num_layers = vision_num_layers
        self.vision_num_heads = vision_num_heads
        self.vision_intermediate_size = vision_intermediate_size
        self.vision_patch_size = vision_patch_size
        self.vision_rope_theta = vision_rope_theta
        self.vision_downsample_ratio = vision_downsample_ratio
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range


class DeepseekV41RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * normed).to(dtype)


class DeepseekV41RotaryEmbedding(nn.Module):
    """YaRN / base interleaved Rotary Embedding producing `(cos, sin)` of shape `[1, S, D_rope // 2]`."""

    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        dim = config.qk_rope_head_dim
        self.dim = dim

        inv_main = 1.0 / (
            config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        inv_comp = 1.0 / (
            config.compress_rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        if config.original_max_position_embeddings > 0:
            def _corrected_dim(rotations: float) -> float:
                return (
                    dim
                    * math.log(config.original_max_position_embeddings / (rotations * 2.0 * math.pi))
                    / (2.0 * math.log(config.compress_rope_theta))
                )

            low = max(math.floor(_corrected_dim(config.beta_fast)), 0)
            high = min(math.ceil(_corrected_dim(config.beta_slow)), dim - 1)
            ramp = (
                (torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)
            ).clamp(0.0, 1.0)
            smooth = 1.0 - ramp
            inv_comp = inv_comp / config.rope_factor * (1.0 - smooth) + inv_comp * smooth

        self.register_buffer("inv_freq_main", inv_main, persistent=False)
        self.register_buffer("inv_freq_comp", inv_comp, persistent=False)

    def forward(
        self,
        ref: torch.Tensor,
        positions: torch.Tensor,
        compressed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq_comp if compressed else self.inv_freq_main
        freqs = positions.float().unsqueeze(-1) * inv_freq.float()
        return freqs.cos(), freqs.sin()


def _apply_interleaved_rope_eager(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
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
# 1. Engram Conditional Memory (`NgramHashState` + `Engram`)
# ============================================================================

def build_engram_hash_tables(
    config: DeepseekV41FlashConfig,
) -> tuple[list[list[int]], list[list[list[int]]], list[list[int]], list[int]]:
    """Deterministically build `(multipliers, primes, offsets, alloc_rows_per_layer)`."""
    active_layer_ids = [lid for lid in config.engram_layer_ids if lid < config.num_hidden_layers]
    n_ngram_orders = config.engram_max_ngram_size - 1
    n_heads = config.engram_n_heads
    align = max(1, int(config.engram_row_align))

    multipliers_all: list[list[int]] = []
    primes_all: list[list[list[int]]] = []
    offsets_all: list[list[int]] = []
    alloc_rows: list[int] = []
    used_primes: set[int] = set()

    for idx, lid in enumerate(active_layer_ids):
        rng = np.random.default_rng(10007 * (lid + 1))
        mults = [
            int((int(rng.integers(1, 2**30, dtype=np.int64)) << 1) | 1)
            for _ in range(config.engram_max_ngram_size)
        ]
        multipliers_all.append(mults)

        layer_primes: list[list[int]] = []
        layer_offsets: list[int] = []
        running_offset = 0
        cursor = int(config.engram_vocab_size)
        for _ in range(n_ngram_orders):
            order_primes: list[int] = []
            for _ in range(n_heads):
                p = _next_prime(cursor, used_primes)
                cursor = p + 2
                order_primes.append(p)
                layer_offsets.append(running_offset)
                running_offset += p
            layer_primes.append(order_primes)
        primes_all.append(layer_primes)
        offsets_all.append(layer_offsets)

        cfg_rows = (
            int(config.engram_num_embeddings[idx])
            if idx < len(config.engram_num_embeddings)
            else running_offset
        )
        raw_rows = max(running_offset, cfg_rows)
        alloc_rows.append(((raw_rows + align - 1) // align) * align)

    return multipliers_all, primes_all, offsets_all, alloc_rows


class DeepseekV41NgramHashState(nn.Module):
    def __init__(
        self,
        config: DeepseekV41FlashConfig,
        multipliers: list[list[int]],
        primes: list[list[list[int]]],
        offsets: list[list[int]],
    ) -> None:
        super().__init__()
        self.max_ngram_size = config.engram_max_ngram_size
        self.pad_id = config.engram_pad_token_id
        self.image_token_id = config.image_token_id
        self.compressed_vocab_size = config.engram_compressed_vocab_size

        token_map = torch.arange(config.vocab_size, dtype=torch.long) % config.engram_compressed_vocab_size
        self.register_buffer("token_map", token_map, persistent=False)
        self.register_buffer("multipliers", torch.tensor(multipliers, dtype=torch.long), persistent=False)
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.long), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seqlen = input_ids.shape[1]
        compressed = self.token_map[input_ids.clamp(min=0, max=self.token_map.shape[0] - 1)].to(torch.long)
        if self.image_token_id >= 0:
            compressed = torch.where(
                input_ids == self.image_token_id,
                torch.full_like(compressed, -1),
                compressed,
            )

        alive = compressed != -1
        pad_tensor = torch.full_like(compressed, int(self.pad_id))
        tokens_by_shift: list[torch.Tensor] = [torch.where(alive, compressed, pad_tensor)]
        for shift in range(1, self.max_ngram_size):
            shifted = torch.full_like(compressed, -1)
            if seqlen > shift:
                shifted[:, shift:] = compressed[:, : seqlen - shift]
            alive = alive & (shifted != -1)
            tokens_by_shift.append(torch.where(alive, shifted, pad_tensor))

        layer_hashes: list[torch.Tensor] = []
        for el in range(self.multipliers.shape[0]):
            rolling = tokens_by_shift[0] * self.multipliers[el, 0]
            parts: list[torch.Tensor] = []
            for idx in range(1, self.max_ngram_size):
                rolling = torch.bitwise_xor(rolling, tokens_by_shift[idx] * self.multipliers[el, idx])
                parts.append(rolling.unsqueeze(-1) % self.primes[el, idx - 1].view(1, 1, -1))
            layer_hashes.append(torch.cat(parts, dim=-1) + self.offsets[el].view(1, 1, -1))
        return torch.stack(layer_hashes, dim=2).to(torch.long)


class DeepseekV41EngramEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(hash_ids, self.weight)


class DeepseekV41Engram(nn.Module):
    def __init__(
        self,
        config: DeepseekV41FlashConfig,
        layer_id: int,
        layer_hash_index: int,
        alloc_num_embeddings: int,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6

        n_hash_cols = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        self.embed = DeepseekV41EngramEmbedding(alloc_num_embeddings, config.engram_head_dim)
        self.wkv = nn.Linear(
            n_hash_cols * config.engram_head_dim,
            config.hidden_size * (config.hc_mult + 1),
            bias=False,
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        engram_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv = self.wkv(self.embed(hash_ids).flatten(-2))
        key_dim = self.hc_mult * self.dim
        key = kv[..., :key_dim].float().view(x.shape[0], x.shape[1], self.hc_mult, self.dim)
        value = kv[..., key_dim:].float()
        weight = self.q_weight.float() * self.k_weight.float()
        h = x.float()
        rstd = torch.rsqrt(h.pow(2).mean(-1) + self.eps) * torch.rsqrt(key.pow(2).mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        if engram_mask is not None:
            gate = torch.where(engram_mask.unsqueeze(-1), gate, torch.zeros_like(gate))
        return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


# ============================================================================
# 2. Cross-Layer Shared-KV & Two-Level Candidate CSA2 Attention
# ============================================================================

class DeepseekV41Compressor(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig, layer_id: int) -> None:
        super().__init__()
        self.compress_ratio = config.compress_ratios[layer_id]
        self.head_dim = config.head_dim
        self.norm = DeepseekV41RMSNorm(config.head_dim, config.rms_norm_eps)
        self.wkv = nn.Linear(config.hidden_size, config.head_dim, bias=False)
        self.wgate = (
            nn.Linear(config.hidden_size, config.head_dim, bias=False)
            if self.compress_ratio > 1
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if ratio == 1:
            return self.norm(self.wkv(x))
        usable = (seqlen // ratio) * ratio
        if usable == 0:
            return x.new_zeros((bsz, 0, self.head_dim))
        x_cut = x[:, :usable]
        n_win = usable // ratio
        kv = self.wkv(x_cut).float().view(bsz, n_win, ratio, self.head_dim)
        assert self.wgate is not None
        score = self.wgate(x_cut).float().view(bsz, n_win, ratio, self.head_dim)
        pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


class DeepseekV41Indexer(nn.Module):
    """Frozen (`@torch.no_grad()`) Two-Level Candidate CSA2 Lightning Indexer."""

    def __init__(self, config: DeepseekV41FlashConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.owns_k = layer_id in config.kv_source_layer_ids
        self.compress_ratio = config.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == config.candidate_source_layer_id
        self.uses_candidates = (
            0 <= config.candidate_source_layer_id < layer_id
            and config.candidate_source_layer_id in config.index_source_layer_ids
        )
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk

        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        if self.owns_k:
            self.wk = nn.Linear(config.head_dim, self.index_head_dim, bias=False)
            self.k_norm = DeepseekV41RMSNorm(self.index_head_dim, config.rms_norm_eps)
        else:
            self.wk = None
            self.k_norm = None
        self.requires_grad_(False)

    @torch.no_grad()
    def compute_index_k(
        self,
        latent: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        assert self.wk is not None and self.k_norm is not None
        k = self.k_norm(self.wk(latent))
        return _apply_interleaved_rope_eager(k.unsqueeze(1), cos_comp, sin_comp).squeeze(1)

    @torch.no_grad()
    def compute_bias_and_candidates(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        index_k: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        prev_candidates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, _ = x.shape
        n_windows = index_k.shape[1]
        if n_windows == 0:
            empty_bias = x.new_zeros((bsz, 1, seqlen, 0), dtype=torch.float32)
            empty_cand = (
                torch.zeros((bsz, seqlen, 0), dtype=torch.bool, device=x.device)
                if self.is_candidate_source
                else prev_candidates
            )
            return empty_bias, empty_cand

        q = self.wq_b(qr).view(bsz, seqlen, self.n_heads, self.index_head_dim)
        q = _apply_interleaved_rope_eager(q.transpose(1, 2), cos_q, sin_q).transpose(1, 2)
        scale = (self.index_head_dim ** -0.5) * (self.n_heads ** -0.5)
        weights = self.weights_proj(x).float() * scale
        raw_scores = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        index_score = (F.relu(raw_scores) * weights.unsqueeze(-1)).sum(dim=2)

        compress_lens = (
            torch.arange(1, seqlen + 1, device=x.device) // self.compress_ratio
        ).view(1, seqlen, 1)
        win_ids = torch.arange(n_windows, device=x.device).view(1, 1, n_windows)
        index_score = index_score.masked_fill(win_ids >= compress_lens, float("-inf"))

        next_candidates = prev_candidates
        if self.is_candidate_source:
            pad_len = (-n_windows) % self.candidate_block_size
            padded = (
                F.pad(index_score, (0, pad_len), value=float("-inf")) if pad_len > 0 else index_score
            )
            block_scores = padded.unflatten(-1, (-1, self.candidate_block_size)).amax(dim=-1)
            num_blocks = block_scores.size(-1)
            last = (compress_lens - 1) // self.candidate_block_size
            block_ids = torch.arange(num_blocks, device=x.device).view(1, 1, num_blocks)
            block_scores = block_scores.masked_fill(
                (compress_lens > 0) & (block_ids == last), float("inf")
            )
            top = block_scores.topk(min(self.candidate_topk_blocks, num_blocks), dim=-1)
            keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                -1, top.indices, top.values > float("-inf")
            )
            next_candidates = keep.repeat_interleave(self.candidate_block_size, dim=-1)[..., :n_windows]
        elif self.uses_candidates and prev_candidates is not None:
            index_score = index_score.masked_fill(~prev_candidates, float("-inf"))

        k_keep = min(self.index_topk, n_windows)
        topk_idx = torch.topk(index_score, k=k_keep, dim=-1, sorted=False).indices
        valid_pick = topk_idx < compress_lens
        bias = index_score.new_full((bsz, seqlen, n_windows), float("-inf"), dtype=torch.float32)
        src = torch.where(
            valid_pick,
            torch.zeros_like(topk_idx, dtype=torch.float32),
            torch.full_like(topk_idx, float("-inf"), dtype=torch.float32),
        )
        bias.scatter_(-1, topk_idx, src)
        return bias.unsqueeze(1), next_candidates


class DeepseekV41GroupedLinear(nn.Module):
    """Block-diagonal group-parallel output projection (`self_attn.wo_a`)."""

    def __init__(self, n_groups: int, in_per_group: int, out_per_group: int) -> None:
        super().__init__()
        self.n_groups = n_groups
        self.in_per_group = in_per_group
        self.out_per_group = out_per_group
        self.weight = nn.Parameter(torch.empty(n_groups * out_per_group, in_per_group))

    def forward(self, attn_out_bshd: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = attn_out_bshd.shape[:2]
        w = self.weight.view(self.n_groups, self.out_per_group, self.in_per_group).transpose(1, 2)
        x = attn_out_bshd.reshape(-1, self.n_groups, self.in_per_group).transpose(0, 1)
        y = torch.bmm(x, w).transpose(0, 1)
        return y.reshape(bsz, seqlen, -1)


class DeepseekV41Attention(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.n_groups = config.o_groups
        self.window_size = config.sliding_window
        self.compress_ratio = config.compress_ratios[layer_id]
        self.scaling = config.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = DeepseekV41RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, config.rms_norm_eps)
        self.wo_a = DeepseekV41GroupedLinear(
            self.n_groups,
            (self.n_heads // self.n_groups) * self.head_dim,
            self.o_lora_rank,
        )
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False)
        self.rotary_emb = DeepseekV41RotaryEmbedding(config)

        self.is_kv_source = self.compress_ratio > 0 and (layer_id in config.kv_source_layer_ids)
        self.is_index_source = self.compress_ratio > 0 and (layer_id in config.index_source_layer_ids)
        self.compressor = DeepseekV41Compressor(config, layer_id) if self.is_kv_source else None
        self.indexer = DeepseekV41Indexer(config, layer_id) if self.is_index_source else None

    def forward(
        self,
        x: torch.Tensor,
        sliding_mask: torch.Tensor,
        shared_compress_kv: torch.Tensor | None = None,
        shared_index_k: torch.Tensor | None = None,
        shared_block_bias: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        bsz, seqlen, _ = x.shape
        pos = torch.arange(seqlen, device=x.device).unsqueeze(0) if position_ids is None else position_ids
        cos, sin = self.rotary_emb(x, pos, compressed=bool(self.compress_ratio > 0))

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_interleaved_rope_eager(q, cos, sin)

        kv = self.kv_norm(self.wkv(x)).unsqueeze(1)
        kv = _apply_interleaved_rope_eager(kv, cos, sin)

        next_compress_kv = shared_compress_kv
        next_index_k = shared_index_k
        next_block_bias = shared_block_bias
        next_candidates = shared_candidates

        if self.compress_ratio > 0:
            ratio = self.compress_ratio
            n_win = seqlen // ratio
            comp_pos = (torch.arange(n_win, device=x.device) * ratio).unsqueeze(0)
            cos_w, sin_w = self.rotary_emb(x, comp_pos, compressed=True)

            latent: torch.Tensor | None = None
            if self.is_kv_source:
                assert self.compressor is not None
                latent = self.compressor(x)
                if self.indexer is not None and self.indexer.owns_k:
                    next_index_k = self.indexer.compute_index_k(latent, cos_w, sin_w)
                comp_kv_rot = _apply_interleaved_rope_eager(latent.unsqueeze(1), cos_w, sin_w)
                next_compress_kv = comp_kv_rot

            if self.is_index_source:
                assert self.indexer is not None and next_index_k is not None
                next_block_bias, next_candidates = self.indexer.compute_bias_and_candidates(
                    x, qr, next_index_k, cos, sin, prev_candidates=next_candidates
                )

            if next_compress_kv is not None and next_compress_kv.shape[2] > 0:
                kv = torch.cat((kv, next_compress_kv), dim=2)
                assert next_block_bias is not None
                full_mask = torch.cat(
                    (sliding_mask.expand(bsz, 1, seqlen, seqlen), next_block_bias),
                    dim=-1,
                )
            else:
                full_mask = sliding_mask
        else:
            full_mask = sliding_mask

        # Eager reference Sink-Attention
        scores = torch.matmul(q.float(), kv.float().transpose(2, 3)) * self.scaling
        scores = scores + full_mask.float()
        sinks = self.attn_sink.float().view(1, -1, 1, 1).expand(bsz, -1, seqlen, 1)
        combined = torch.cat((scores, sinks), dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = combined.softmax(dim=-1, dtype=torch.float32)[..., :-1]
        dropout_p = 0.0 if not self.training else self.attention_dropout
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=self.training)
        attn_out = torch.matmul(probs.to(kv.dtype), kv)

        attn_out = _apply_interleaved_rope_eager(attn_out, cos, -sin).transpose(1, 2).contiguous()
        out = self.wo_b(self.wo_a(attn_out))
        return out, next_compress_kv, next_index_k, next_block_bias, next_candidates


# ============================================================================
# 3. Clamped SwiGLU Sparse MoE + Shared Expert + Single-Pass mHC Block
# ============================================================================

class DeepseekV41Gate(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.scoring_func = config.scoring_func
        self.gate_temp = config.gate_temp
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.vision_enabled = config.vision_enabled

        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        self.register_buffer("bias", torch.zeros(config.n_routed_experts, dtype=torch.float32))
        if config.vision_enabled:
            self.register_buffer("bias_vl", torch.zeros(config.n_routed_experts, dtype=torch.float32))
        else:
            self.bias_vl = None

    def forward(
        self,
        flat_x: torch.Tensor,
        flat_image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(flat_x.float(), self.weight.float()) / self.gate_temp
        if self.scoring_func == "sqrtsoftplus":
            scores = F.softplus(logits).sqrt()
        elif self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1)
        else:
            raise ValueError(f"Unsupported scoring_func={self.scoring_func!r}")
        bias = self.bias
        if flat_image_mask is not None and self.bias_vl is not None:
            bias = torch.where(flat_image_mask.unsqueeze(-1), self.bias_vl, self.bias)
        indices = torch.topk(scores + bias, k=self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.routed_scaling_factor, indices


class DeepseekV41Experts(nn.Module):
    """3D stacked routed experts (`[E, 2*I, H]` & `[E, H, I]`) with `swiglu_limit` clamping."""

    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.act_fn_name = "silu"

        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.intermediate_size)
        )

    def forward(
        self,
        flat_x: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        anchor = (
            flat_x[:0].sum()
            + topk_weights[:0].sum().to(flat_x.dtype)
            + self.gate_up_proj[:0].sum().to(flat_x.dtype)
            + self.down_proj[:0].sum().to(flat_x.dtype)
        )
        accum = flat_x.new_zeros(flat_x.shape) + anchor
        for expert_idx in range(self.num_experts):
            mask = topk_indices == expert_idx
            if not mask.any():
                continue
            slot_idx, token_idx = torch.where(mask.transpose(0, 1))
            cur_x = flat_x.index_select(0, token_idx)
            gate, up = F.linear(cur_x, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            if self.swiglu_limit > 0.0:
                gate = gate.clamp(max=self.swiglu_limit)
                up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            inter = F.silu(gate) * up
            cur_out = F.linear(inter, self.down_proj[expert_idx])
            w = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            accum = accum.index_add(0, token_idx, (cur_out * w).to(accum.dtype))
        return accum


class DeepseekV41SharedMLP(nn.Module):
    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float = 10.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, inter_dim, bias=False)
        self.up_proj = nn.Linear(dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, dim, bias=False)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.swiglu_limit > 0.0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(F.silu(gate) * up)


class DeepseekV41MoE(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.gate = DeepseekV41Gate(config)
        self.experts = DeepseekV41Experts(config)
        self.shared_experts = DeepseekV41SharedMLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            swiglu_limit=config.swiglu_limit,
        )

    def forward(
        self,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        flat_x = x.view(-1, dim)
        flat_mask = None if image_mask is None else image_mask.reshape(-1)
        weights, indices = self.gate(flat_x, flat_mask)
        routed = self.experts(flat_x, indices, weights).view(bsz, seqlen, dim)
        return routed + self.shared_experts(x)


class DeepseekV41Block(nn.Module):
    """Single-Pass mHC Decoder Block (`pre_mix` carried across sublayers)."""

    def __init__(
        self,
        config: DeepseekV41FlashConfig,
        layer_id: int,
        engram_hash_idx: int | None = None,
        engram_alloc_rows: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = config.rms_norm_eps
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps

        self.engram = (
            DeepseekV41Engram(config, layer_id, engram_hash_idx, engram_alloc_rows)
            if engram_hash_idx is not None
            else None
        )
        self.self_attn = DeepseekV41Attention(config, layer_id)
        self.mlp = DeepseekV41MoE(config)
        self.attn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps)

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.full((3,), 0.1, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.full((3,), 0.1, dtype=torch.float32))

    def hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, hc_fn.float()) * rsqrt
        m = self.hc_mult
        scale = hc_scale.float()
        base = hc_base.float()
        pre = torch.sigmoid(mixes[..., :m] * scale[0] + base[:m]) + self.hc_eps
        post = 2.0 * torch.sigmoid(mixes[..., m : 2 * m] * scale[1] + base[m : 2 * m])
        comb = (mixes[..., 2 * m :] * scale[2] + base[2 * m :]).view(*mixes.shape[:-1], m, m)
        comb = comb.softmax(dim=-1) + self.hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(max(0, self.hc_sinkhorn_iters - 1)):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(
        sub_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        dtype = residual.dtype
        mixed = post.to(dtype).unsqueeze(-1) * sub_out.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), residual
        )
        return mixed

    def forward(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        sliding_mask: torch.Tensor,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        shared_compress_kv: torch.Tensor | None = None,
        shared_index_k: torch.Tensor | None = None,
        shared_block_bias: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if self.engram is not None and engram_hashes is not None:
            x = self.engram(x, engram_hashes[:, :, self.engram.layer_hash_index, :], engram_mask)

        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        attn_in = self.attn_norm(self.hc_pre(x, pre_mix))
        (
            attn_out,
            shared_compress_kv,
            shared_index_k,
            shared_block_bias,
            shared_candidates,
        ) = self.self_attn(
            attn_in,
            sliding_mask=sliding_mask,
            shared_compress_kv=shared_compress_kv,
            shared_index_k=shared_index_k,
            shared_block_bias=shared_block_bias,
            shared_candidates=shared_candidates,
            position_ids=position_ids,
        )
        x = self.hc_post(attn_out, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        ffn_in = self.ffn_norm(self.hc_pre(x, attn_pre))
        ffn_out = self.mlp(ffn_in, image_mask=image_mask)
        x = self.hc_post(ffn_out, residual, ffn_post, ffn_comb)
        return (
            x,
            ffn_pre,
            shared_compress_kv,
            shared_index_k,
            shared_block_bias,
            shared_candidates,
        )


# ============================================================================
# 4. DeepSeek ViT + Spatial-Unfold Aligner (Multimodal Vision Tower)
# ============================================================================

def _apply_vision_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(dtype)


class DeepseekV41VisionAttention(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.n_heads = config.vision_num_heads
        self.head_dim = config.vision_hidden_size // config.vision_num_heads
        self.wqkv = nn.Linear(config.vision_hidden_size, 3 * config.vision_hidden_size, bias=True)
        self.wo = nn.Linear(config.vision_hidden_size, config.vision_hidden_size, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, n_patches, _ = x.shape
        q, k, v = self.wqkv(x).chunk(3, dim=-1)
        q = _apply_vision_rotary(q.view(bsz, n_patches, self.n_heads, self.head_dim), cos, sin)
        k = _apply_vision_rotary(k.view(bsz, n_patches, self.n_heads, self.head_dim), cos, sin)
        v = v.view(bsz, n_patches, self.n_heads, self.head_dim)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.wo(out.transpose(1, 2).reshape(bsz, n_patches, -1))


class DeepseekV41VisionMLP(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(
            config.vision_hidden_size, 2 * config.vision_intermediate_size, bias=False
        )
        self.w2 = nn.Linear(
            config.vision_intermediate_size, config.vision_hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class DeepseekV41VisionBlock(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.norm1 = DeepseekV41RMSNorm(config.vision_hidden_size, 1e-6)
        self.attn = DeepseekV41VisionAttention(config)
        self.norm2 = DeepseekV41RMSNorm(config.vision_hidden_size, 1e-6)
        self.mlp = DeepseekV41VisionMLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class DeepseekV41ViT(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.patch_size = config.vision_patch_size
        self.vision_dim = config.vision_hidden_size
        self.rope_dim = config.vision_hidden_size // config.vision_num_heads // 2
        self.rope_theta = config.vision_rope_theta

        self.proj = nn.Linear(3 * (self.patch_size ** 2), self.vision_dim, bias=True)
        self.blocks = nn.ModuleList(
            [DeepseekV41VisionBlock(config) for _ in range(config.vision_num_layers)]
        )
        self.norm = DeepseekV41RMSNorm(self.vision_dim, 1e-6)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32) / self.rope_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_2d_cos_sin(
        self, ref: torch.Tensor, n_h: int, n_w: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hpos = torch.arange(n_h, device=ref.device).unsqueeze(1).expand(n_h, n_w)
        wpos = torch.arange(n_w, device=ref.device).unsqueeze(0).expand(n_h, n_w)
        grid = torch.stack((hpos, wpos), dim=-1).reshape(-1, 2, 1).float()
        freqs = (grid * self.inv_freq.to(device=ref.device, dtype=torch.float32)).flatten(1)
        cos = freqs.cos().view(1, n_h * n_w, 1, -1)
        sin = freqs.sin().view(1, n_h * n_w, 1, -1)
        return cos, sin

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """`pixel_values`: `[N_img, 3, H_img, W_img]` -> `(features [N_img, n_h*n_w, C], n_h, n_w)`."""
        n_img, channels, h_img, w_img = pixel_values.shape
        p = self.patch_size
        n_h = h_img // p
        n_w = w_img // p
        patches = (
            pixel_values.view(n_img, channels, n_h, p, n_w, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(n_img, n_h * n_w, channels * p * p)
            .to(dtype=self.proj.weight.dtype)
        )
        x = self.proj(patches)
        cos, sin = self._build_2d_cos_sin(x, n_h, n_w)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x), n_h, n_w


class DeepseekV41Aligner(nn.Module):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__()
        self.downsample_ratio = config.vision_downsample_ratio
        in_dim = config.vision_hidden_size * (self.downsample_ratio ** 2)
        self.w1 = nn.Linear(in_dim, config.hidden_size, bias=True)
        self.w2 = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        """Eager reference matching upstream `F.unfold` spatial downsampling."""
        n_img, _, c_dim = x.shape
        r = self.downsample_ratio
        chw = x.view(n_img, n_h, n_w, c_dim).permute(0, 3, 1, 2)
        pad_h = (-n_h) % r
        pad_w = (-n_w) % r
        if pad_h > 0 or pad_w > 0:
            chw = F.pad(chw, (0, pad_w, 0, pad_h))
        unfolded = F.unfold(chw, kernel_size=r, stride=r).transpose(1, 2).reshape(-1, c_dim * r * r)
        return self.w2(F.gelu(self.w1(unfolded)))


# ============================================================================
# 5. Top-Level `DeepseekV41FlashModel` & `DeepseekV41FlashForCausalLM`
# ============================================================================

class DeepseekV41FlashPreTrainedModel(PreTrainedModel):
    config_class = DeepseekV41FlashConfig
    base_model_prefix = "model"
    _no_split_modules = ["DeepseekV41Block", "DeepseekV41VisionBlock"]
    _supports_sdpa = True

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None and not module.bias.is_meta:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41EngramEmbedding):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41GroupedLinear):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41Experts):
            if not module.gate_up_proj.is_meta:
                nn.init.normal_(module.gate_up_proj, mean=0.0, std=std)
                nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41Gate):
            if not module.weight.is_meta:
                nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41RMSNorm):
            if not module.weight.is_meta:
                nn.init.ones_(module.weight)
        elif isinstance(module, DeepseekV41Block):
            if not module.hc_attn_fn.is_meta:
                nn.init.normal_(module.hc_attn_fn, mean=0.0, std=std)
                nn.init.normal_(module.hc_ffn_fn, mean=0.0, std=std)
                nn.init.zeros_(module.hc_attn_base)
                nn.init.zeros_(module.hc_ffn_base)
                nn.init.constant_(module.hc_attn_scale, 0.1)
                nn.init.constant_(module.hc_ffn_scale, 0.1)


class DeepseekV41FlashModel(DeepseekV41FlashPreTrainedModel):
    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__(config)
        self.hc_mult = config.hc_mult
        self.sliding_window = config.sliding_window

        active_engram_layers = [
            lid for lid in config.engram_layer_ids if lid < config.num_hidden_layers
        ]
        if active_engram_layers:
            mults, primes, offsets, alloc_rows = build_engram_hash_tables(config)
            self.engram_hash = DeepseekV41NgramHashState(config, mults, primes, offsets)
            engram_map = {
                lid: (idx, alloc_rows[idx]) for idx, lid in enumerate(active_engram_layers)
            }
        else:
            self.engram_hash = None
            engram_map = {}

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        init_pre = torch.zeros((1, 1, config.hc_mult), dtype=torch.float32)
        if not init_pre.is_meta:
            init_pre[0, 0, 0] = 1.0
        self.register_buffer("init_pre_mix", init_pre, persistent=False)

        self.layers = nn.ModuleList(
            [
                DeepseekV41Block(
                    config,
                    layer_id=lid,
                    engram_hash_idx=engram_map[lid][0] if lid in engram_map else None,
                    engram_alloc_rows=engram_map[lid][1] if lid in engram_map else 0,
                )
                for lid in range(config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps)

        if config.vision_enabled:
            self.vision = DeepseekV41ViT(config)
            self.aligner = DeepseekV41Aligner(config)
            self.image_start = nn.Parameter(torch.zeros(config.hidden_size))
            self.image_end = nn.Parameter(torch.zeros(config.hidden_size))
            self.image_newline = nn.Parameter(torch.zeros(config.hidden_size))
        else:
            self.vision = None
            self.aligner = None
            self.image_start = None
            self.image_end = None
            self.image_newline = None

        self.post_init()

    @staticmethod
    def _build_sliding_mask_eager(ref: torch.Tensor, window_size: int) -> torch.Tensor:
        seq_len = ref.shape[1]
        pos = torch.arange(seq_len, device=ref.device)
        valid = (pos.unsqueeze(0) <= pos.unsqueeze(1)) & (
            (pos.unsqueeze(1) - pos.unsqueeze(0)) < window_size
        )
        mask = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32, device=ref.device)
        return mask.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))

    def _merge_vision_eager(
        self,
        h: torch.Tensor,
        pixel_values: torch.Tensor,
        token_types: torch.Tensor,
    ) -> torch.Tensor:
        assert self.vision is not None and self.aligner is not None
        assert (
            self.image_start is not None
            and self.image_end is not None
            and self.image_newline is not None
        )
        vis_tokens, n_h, n_w = self.vision(pixel_values)
        vis_embeds = self.aligner(vis_tokens, n_h, n_w)

        dtype = h.dtype
        flat_h = h.reshape(-1, h.shape[-1])
        flat_t = token_types.reshape(-1)
        anchor = (
            vis_embeds[:0].sum()
            + self.image_start[:0].sum()
            + self.image_end[:0].sum()
            + self.image_newline[:0].sum()
        ).to(dtype)
        out = flat_h.clone() + anchor
        img_mask = flat_t == 0
        num_img = int(img_mask.sum().item())
        if num_img > 0:
            out = out.masked_scatter(img_mask.unsqueeze(-1), vis_embeds[:num_img].to(dtype))
        for code, delim in ((1, self.image_start), (2, self.image_end), (3, self.image_newline)):
            d_mask = flat_t == code
            if bool(d_mask.any().item()):
                out = torch.where(d_mask.unsqueeze(-1), delim.to(dtype).unsqueeze(0), out)
        return out.view_as(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        token_types: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        bsz, seqlen = input_ids.shape
        image_mask = None if token_types is None else (token_types >= 0)
        engram_mask = None if image_mask is None else (~image_mask)
        engram_hashes = self.engram_hash(input_ids) if self.engram_hash is not None else None

        h = self.embed_tokens(input_ids)
        if self.vision is not None and pixel_values is not None and token_types is not None:
            h = self._merge_vision_eager(h, pixel_values, token_types)

        h = h.unsqueeze(2).expand(bsz, seqlen, self.hc_mult, -1).contiguous()
        pre_mix = self.init_pre_mix.float().expand(bsz, seqlen, self.hc_mult)
        sliding_mask = self._build_sliding_mask_eager(h, self.sliding_window)

        shared_compress_kv: torch.Tensor | None = None
        shared_index_k: torch.Tensor | None = None
        shared_block_bias: torch.Tensor | None = None
        shared_candidates: torch.Tensor | None = None

        for layer in self.layers:
            (
                h,
                pre_mix,
                shared_compress_kv,
                shared_index_k,
                shared_block_bias,
                shared_candidates,
            ) = layer(
                h,
                pre_mix=pre_mix,
                sliding_mask=sliding_mask,
                engram_hashes=engram_hashes,
                engram_mask=engram_mask,
                image_mask=image_mask,
                shared_compress_kv=shared_compress_kv,
                shared_index_k=shared_index_k,
                shared_block_bias=shared_block_bias,
                shared_candidates=shared_candidates,
                position_ids=position_ids,
            )

        collapsed = DeepseekV41Block.hc_pre(h, pre_mix)
        normed = self.norm(collapsed)
        return MoeModelOutputWithPast(last_hidden_state=normed)


class DeepseekV41FlashForCausalLM(DeepseekV41FlashPreTrainedModel):
    _tied_weights_keys: list[str] = []

    def __init__(self, config: DeepseekV41FlashConfig) -> None:
        super().__init__(config)
        self.model = DeepseekV41FlashModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        token_types: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            token_types=token_types,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
