# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Surgical in-memory HuggingFace module rewrites for DeepSeek-V2, V2-Lite, V3, R1, and V3.2-DSA.

Every rewrite preserves 100% of HuggingFace checkpoint parameter names and shapes while making
the traced graph SSA-pure, static-shape, and maximally partitionable across TP, EP, ETP, PP, and DP:
  1. MLA `expand_kv` (`V2`, `V3`, `V3.2`): Replaces broken inplace slice-`.copy_` and `Expand(1 -> H^)`
     head-freezing with 3D `kv_b_proj` + `deepseek_mla_concat_kv(k_nope, k_rot)`.
  2. V2 Complex RoPE (`DeepseekV2RotaryEmbedding` + `DeepseekV2Attention`): Replaces `torch.polar` +
     `view_as_complex` / `view_as_real` with bit-identical real interleaved `(cos, sin)` `IRDimops`.
  3. V3.2 Sparse Attention (`DeepseekV32Attention`): Wraps `@torch.no_grad()` `DeepseekV32Indexer` +
     scatter mask in `deepseek_v32_dsa_index_mask` and marks frozen indexer weights `requires_grad_(False)`.
  4. Sparse MoE (`DeepseekV2Moe`, `DeepseekV3MoE`, `DeepseekV32MoE`): Supports both `expand_moe_ops=False`
     (default fused `deepseek_moe_grouped_gemm`) and `expand_moe_ops=True` (`permute -> chunk -> grouped_linear`).
  5. Biased Row-TP Linears: Decouples additive bias from `o_proj` / `down_proj` when bias is enabled.
  6. `DeepseekCausalLMTaskWrapper`: Replaces `reduction='mean'` CrossEntropy (`N^ C^`) with sharded
     `reduction='sum' / valid_token_count` (`N C^`), eliminating the multi-GiB FP32 logits AllGather.
"""

from __future__ import annotations

from dataclasses import dataclass
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2MLP,
    DeepseekV2Moe,
    DeepseekV2RotaryEmbedding,
    eager_attention_forward as v2_eager_attention_forward,
)
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3MLP,
    DeepseekV3MoE,
    apply_rotary_pos_emb as v3_apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave as v3_apply_rotary_pos_emb_interleave,
    eager_attention_forward as v3_eager_attention_forward,
)
from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
    DeepseekV32Attention,
    DeepseekV32MLP,
    DeepseekV32MoE,
    apply_rotary_pos_emb_interleave as v32_apply_rotary_pos_emb_interleave,
    eager_attention_forward as v32_eager_attention_forward,
)
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Attention,
    DeepseekV4CSACompressor,
    DeepseekV4GroupedLinear,
    DeepseekV4HCACompressor,
    DeepseekV4HyperConnection,
    DeepseekV4MLP,
    DeepseekV4SparseMoeBlock,
    DeepseekV4UnweightedRMSNorm,
)

from examples.Deepseek.ops.mla_ops import (
    deepseek_mla_concat_kv,
    deepseek_v32_dsa_index_mask,
)
from examples.Deepseek.ops.moe_ops import (
    _apply_act,
    deepseek_grouped_linear,
    deepseek_moe_grouped_gemm,
    deepseek_moe_permute,
    deepseek_moe_unpermute,
    deepseek_v2_moe_route,
    deepseek_v3_moe_route,
    deepseek_v4_hash_route,
    deepseek_v4_topk_route,
)
from examples.Deepseek.ops.v4_ops import (
    apply_v4_interleaved_rope,
    deepseek_v4_csa_block_bias,
    deepseek_v4_grouped_linear,
    deepseek_v4_hca_block_bias,
    deepseek_v4_sink_attn,
    deepseek_v4_sinkhorn,
)
from examples.Deepseek.ops.v41_ops import (
    deepseek_engram_lookup,
    deepseek_engram_ngram_hash,
    deepseek_v41_csa2_block_bias,
    deepseek_v41_csa2_candidate_index,
    deepseek_v41_csa2_candidate_source,
    deepseek_v41_embed_scatter,
    deepseek_v41_hc_split_sinkhorn,
    deepseek_v41_index_k,
    deepseek_v41_signed_sqrt_gate,
    deepseek_v41_sliding_mask,
    deepseek_v41_topk_route,
    deepseek_v41_topk_route_vl,
)
from examples.Deepseek.modeling_deepseek_v41 import (
    DeepseekV41Aligner,
    DeepseekV41Attention,
    DeepseekV41Block,
    DeepseekV41Engram,
    DeepseekV41EngramEmbedding,
    DeepseekV41FlashModel,
    DeepseekV41GroupedLinear,
    DeepseekV41MoE,
    DeepseekV41NgramHashState,
    DeepseekV41VisionAttention,
)


@dataclass
class RewriteConfig:
    """Declarative toggles for DeepSeek graph rewrites."""

    expand_moe_ops: bool = False  # Default False: fused `deepseek_moe_grouped_gemm`
    sum_ce_loss: bool = True
    decouple_row_tp_bias: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "expand_moe_ops": self.expand_moe_ops,
            "sum_ce_loss": self.sum_ce_loss,
            "decouple_row_tp_bias": self.decouple_row_tp_bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewriteConfig":
        if not data:
            return cls()
        return cls(
            expand_moe_ops=bool(data.get("expand_moe_ops", False)),
            sum_ce_loss=bool(data.get("sum_ce_loss", True)),
            decouple_row_tp_bias=bool(data.get("decouple_row_tp_bias", True)),
        )


# ============================================================================
# 1. Biased Row-Parallel Linear Bias Decoupling
# ============================================================================

def _patch_row_parallel_linear_bias(linear: nn.Linear) -> bool:
    if linear.bias is None:
        return False

    def _decoupled_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, None)
        return out + self.bias

    linear.forward = types.MethodType(_decoupled_linear_forward, linear)
    return True


# ============================================================================
# 2. DeepSeek-V2 Real Interleaved RoPE + Head-Parallel MLA
# ============================================================================

@torch.no_grad()
def _v2_rotary_forward(
    self: DeepseekV2RotaryEmbedding,
    x: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = position_ids[..., None].float() * self.inv_freq.to(dtype=torch.float32)
    cos = torch.cos(freqs) * self.attention_scaling
    sin = torch.sin(freqs) * self.attention_scaling
    return cos, sin


def _v2_apply_real_interleaved_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Matches `view_as_real(view_as_complex(x.float().reshape(..., -1, 2)) * freqs_cis.unsqueeze(1)).flatten(3)`
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)

    qf = xq.float()
    kf = xk.float()
    q_even, q_odd = qf[..., 0::2], qf[..., 1::2]
    k_even, k_odd = kf[..., 0::2], kf[..., 1::2]

    xq_out = torch.stack((q_even * cos_u - q_odd * sin_u, q_even * sin_u + q_odd * cos_u), dim=-1).flatten(3)
    xk_out = torch.stack((k_even * cos_u - k_odd * sin_u, k_even * sin_u + k_odd * cos_u), dim=-1).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def _v2_attention_forward(
    self: DeepseekV2Attention,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

    if self.q_lora_rank is None:
        q = self.q_proj(hidden_states)
    else:
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q = q.view(query_shape).transpose(1, 2)
    q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_nope, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv_nope = self.kv_a_layernorm(kv_nope)
    k_pe = k_pe.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

    assert position_embeddings is not None
    cos, sin = position_embeddings
    q_pe, k_pe = _v2_apply_real_interleaved_rope(q_pe, k_pe, cos, sin)

    query_states = torch.cat((q_nope, q_pe), dim=-1)

    # 3D `kv_b_proj` + `deepseek_mla_concat_kv` keeps head dimension cleanly sharded across TP
    kv_proj = self.kv_b_proj(kv_nope).view(
        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
    ).transpose(1, 2)
    k_nope_heads, value_states = torch.split(kv_proj, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
    key_states = deepseek_mla_concat_kv(k_nope_heads, k_pe)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, v2_eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


# ============================================================================
# 3. DeepSeek-V3 / R1 Head-Parallel MLA & DeepSeek-V3.2 DSA MLA
# ============================================================================

def _v3_attention_forward(
    self: DeepseekV3Attention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

    if self.q_lora_rank is None:
        q_states = self.q_proj(hidden_states)
    else:
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q_states = q_states.view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_nope, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv_nope = self.kv_a_layernorm(kv_nope)
    k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

    cos, sin = position_embeddings
    if self.config.rope_interleave:
        q_rot, k_rot = v3_apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    else:
        q_rot, k_rot = v3_apply_rotary_pos_emb(q_rot, k_rot, cos, sin)

    query_states = torch.cat((q_pass, q_rot), dim=-1)

    kv_proj = self.kv_b_proj(kv_nope).view(
        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
    ).transpose(1, 2)
    k_nope_heads, value_states = torch.split(kv_proj, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
    key_states = deepseek_mla_concat_kv(k_nope_heads, k_rot)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, v3_eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _v32_attention_forward(
    self: DeepseekV32Attention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    past_key_values: Any = None,
    position_ids: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

    q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
    q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv_pass = self.kv_a_layernorm(kv_pass)
    k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

    cos, sin = position_embeddings
    q_rot, k_rot = v32_apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    query_states = torch.cat((q_pass, q_rot), dim=-1)

    kv_proj = self.kv_b_proj(kv_pass).view(
        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
    ).transpose(1, 2)
    k_nope_heads, value_states = torch.split(kv_proj, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
    key_states = deepseek_mla_concat_kv(k_nope_heads, k_rot)

    idx = self.indexer
    index_mask = deepseek_v32_dsa_index_mask(
        hidden_states,
        q_resid,
        cos,
        sin,
        attention_mask[:, 0, :, :],
        idx.wq_b.weight,
        idx.wk.weight,
        idx.k_norm.weight,
        idx.k_norm.bias,
        idx.weights_proj.weight,
        n_heads=idx.n_heads,
        head_dim=idx.head_dim,
        qk_rope_head_dim=idx.qk_rope_head_dim,
        index_topk=idx.index_topk,
        k_norm_eps=idx.k_norm.eps,
    )

    if attention_mask.dtype == torch.bool:
        attention_mask = attention_mask & ~index_mask
    else:
        attention_mask = attention_mask.masked_fill(index_mask, torch.finfo(hidden_states.dtype).min)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, v32_eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        indices=None,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


# ============================================================================
# 4. Sparse MoE Blocks (`DeepseekV2Moe`, `DeepseekV3MoE`, `DeepseekV32MoE`)
# ============================================================================

def _dispatch_routed_experts(
    flat_hidden: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    experts_mod: nn.Module,
    expand_moe_ops: bool,
) -> torch.Tensor:
    num_experts = int(experts_mod.num_experts)
    act_fn_name = str(experts_mod.config.hidden_act) if hasattr(experts_mod, "config") else "silu"
    swiglu_limit = float(getattr(experts_mod, "limit", 0.0) or 0.0)
    if not expand_moe_ops:
        return deepseek_moe_grouped_gemm(
            flat_hidden,
            topk_weights,
            topk_indices,
            experts_mod.gate_up_proj,
            experts_mod.down_proj,
            act_fn_name=act_fn_name,
            local_expert_start=0,
            local_expert_end=num_experts,
            swiglu_limit=swiglu_limit,
        )

    num_tokens = flat_hidden.shape[0]
    permuted_x, expert_counts, sorted_tokens, sorted_probs = deepseek_moe_permute(
        flat_hidden,
        topk_weights,
        topk_indices,
        num_experts=num_experts,
    )
    gate_weight, up_weight = torch.chunk(experts_mod.gate_up_proj, 2, dim=1)
    gate_out = deepseek_grouped_linear(
        permuted_x, gate_weight, expert_counts, local_expert_start=0, local_expert_end=num_experts
    )
    up_out = deepseek_grouped_linear(
        permuted_x, up_weight, expert_counts, local_expert_start=0, local_expert_end=num_experts
    )
    if swiglu_limit > 0.0:
        gate_out = gate_out.clamp(max=swiglu_limit)
        up_out = up_out.clamp(min=-swiglu_limit, max=swiglu_limit)
    inter = _apply_act(gate_out, act_fn_name) * up_out
    down_out = deepseek_grouped_linear(
        inter, experts_mod.down_proj, expert_counts, local_expert_start=0, local_expert_end=num_experts
    )
    return deepseek_moe_unpermute(down_out, sorted_tokens, sorted_probs, num_tokens=num_tokens)


def _make_v2_moe_forward(expand_moe_ops: bool):
    def _v2_moe_forward(self: DeepseekV2Moe, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])

        gate = self.gate
        n_group = int(gate.num_group) if gate.num_group is not None else 1
        topk_group = int(gate.topk_group) if gate.topk_group is not None else 1
        topk_method = str(gate.topk_method or "greedy")

        topk_weights, topk_indices = deepseek_v2_moe_route(
            flat_hidden,
            gate.weight,
            top_k=int(gate.top_k),
            n_group=n_group,
            topk_group=topk_group,
            topk_method=topk_method,
            routed_scaling_factor=float(gate.routed_scaling_factor),
        )
        routed_out = _dispatch_routed_experts(
            flat_hidden, topk_weights, topk_indices, self.experts, expand_moe_ops=expand_moe_ops
        ).view(*orig_shape)
        return routed_out + self.shared_experts(residuals)

    return _v2_moe_forward


def _make_v3_moe_forward(expand_moe_ops: bool):
    def _v3_moe_forward(self: DeepseekV3MoE | DeepseekV32MoE, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])

        gate = self.gate
        topk_weights, topk_indices = deepseek_v3_moe_route(
            flat_hidden,
            gate.weight,
            gate.e_score_correction_bias,
            top_k=int(gate.top_k),
            n_group=int(gate.num_group),
            topk_group=int(gate.topk_group),
            norm_topk_prob=bool(gate.norm_topk_prob),
            routed_scaling_factor=float(gate.routed_scaling_factor),
        )
        routed_out = _dispatch_routed_experts(
            flat_hidden, topk_weights, topk_indices, self.experts, expand_moe_ops=expand_moe_ops
        ).view(*orig_shape)
        return routed_out + self.shared_experts(residuals)

    return _v3_moe_forward


# ============================================================================
# 4b. DeepSeek-V4 (mHC + HCA/CSA Compressors + Sink Attention + Hash/TopK MoE)
# ============================================================================

def _v4_unweighted_rms_norm_forward(self: DeepseekV4UnweightedRMSNorm, x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


def _v4_hyper_connection_forward(
    self: DeepseekV4HyperConnection,
    hidden_streams: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len = hidden_streams.shape[:2]
    hc = self.hc_mult

    flattened = hidden_streams.view(batch_size, seq_len, -1).float()
    flattened = self.input_norm(flattened)
    flattened = F.linear(flattened, self.fn.float())

    pre_w = flattened[..., :hc]
    post_w = flattened[..., hc : 2 * hc]
    comb_w = flattened[..., 2 * hc :].view(batch_size, seq_len, hc, hc)

    pre_b = self.base[:hc]
    post_b = self.base[hc : 2 * hc]
    comb_b = self.base[2 * hc :].view(hc, hc)

    pre_scale = self.scale[0]
    post_scale = self.scale[1]
    comb_scale = self.scale[2]

    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
    post = 2 * torch.sigmoid(post_w * post_scale + post_b)
    comb = deepseek_v4_sinkhorn(
        comb_w * comb_scale + comb_b,
        hc_eps=float(self.hc_eps),
        hc_sinkhorn_iters=int(self.hc_sinkhorn_iters),
    )

    collapsed = (pre.unsqueeze(-1) * hidden_streams).sum(dim=2).to(hidden_streams.dtype)
    return post, comb, collapsed


def _v4_hca_compressor_forward(
    self: DeepseekV4HCACompressor,
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    position_ids: torch.Tensor,
    past_key_values: Any,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, _, _ = hidden_states.shape
    kv = self.kv_proj(hidden_states)
    gate = self.gate_proj(hidden_states)
    usable = (kv.shape[1] // self.compress_rate) * self.compress_rate
    chunk_kv = kv[:, :usable]
    chunk_gate = gate[:, :usable]

    if chunk_kv.shape[1] > 0:
        n_windows = chunk_kv.shape[1] // self.compress_rate
        chunk_kv = chunk_kv.view(batch, n_windows, self.compress_rate, -1)
        chunk_gate = chunk_gate.view(batch, n_windows, self.compress_rate, -1) + self.position_bias
        compressed = self.kv_norm(
            (chunk_kv * chunk_gate.softmax(dim=2, dtype=torch.float32).to(chunk_kv.dtype)).sum(dim=2)
        )
        positions = torch.arange(n_windows, device=compressed.device)
        positions = (positions * self.compress_rate).unsqueeze(0).expand(batch, -1)
        cos, sin = self.rotary_emb(compressed, position_ids=positions, layer_type=self.rope_layer_type)
        compressed = apply_v4_interleaved_rope(compressed.unsqueeze(1), cos, sin).squeeze(1)
    else:
        compressed = chunk_kv.new_zeros((batch, 0, self.head_dim))

    compressed_kv = compressed.unsqueeze(1)
    seq_len = position_ids.shape[1]
    if seq_len == 1 or compressed_kv.shape[2] == 0:
        return compressed_kv, None

    block_bias = deepseek_v4_hca_block_bias(
        compressed_kv,
        position_ids,
        compress_rate=int(self.compress_rate),
    )
    return compressed_kv, block_bias


def _v4_csa_compressor_forward(
    self: DeepseekV4CSACompressor,
    hidden_states: torch.Tensor,
    q_residual: torch.Tensor,
    position_ids: torch.Tensor,
    past_key_values: Any,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, _, _ = hidden_states.shape
    kv = self.kv_proj(hidden_states)
    gate = self.gate_proj(hidden_states)
    usable = (kv.shape[1] // self.compress_rate) * self.compress_rate
    chunk_kv = kv[:, :usable]
    chunk_gate = gate[:, :usable]

    if chunk_kv.shape[1] == 0:
        return chunk_kv.new_zeros((batch, 1, 0, self.head_dim)), None

    n_windows = chunk_kv.shape[1] // self.compress_rate
    ratio = self.compress_rate
    chunk_kv = chunk_kv.view(batch, n_windows, ratio, -1)
    chunk_gate = chunk_gate.view(batch, n_windows, ratio, -1) + self.position_bias

    zero_kv_w0 = chunk_kv.new_zeros((batch, 1, ratio, self.head_dim))
    min_gate_val = float(torch.finfo(chunk_gate.dtype).min)
    neg_gate_w0 = chunk_gate.new_full((batch, 1, ratio, self.head_dim), min_gate_val)
    if n_windows > 1:
        first_half_kv = torch.cat((zero_kv_w0, chunk_kv[:, :-1, :, : self.head_dim]), dim=1)
        first_half_gate = torch.cat((neg_gate_w0, chunk_gate[:, :-1, :, : self.head_dim]), dim=1)
    else:
        first_half_kv = zero_kv_w0
        first_half_gate = neg_gate_w0
    new_kv = torch.cat((first_half_kv, chunk_kv[..., self.head_dim :]), dim=2)
    new_gate = torch.cat((first_half_gate, chunk_gate[..., self.head_dim :]), dim=2)

    compressed = self.kv_norm(
        (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)
    )
    positions = torch.arange(n_windows, device=compressed.device)
    positions = (positions * self.compress_rate).unsqueeze(0).expand(batch, -1)
    cos_w, sin_w = self.rotary_emb(compressed, position_ids=positions, layer_type=self.rope_layer_type)
    compressed = apply_v4_interleaved_rope(compressed.unsqueeze(1), cos_w, sin_w).squeeze(1)
    compressed_kv = compressed.unsqueeze(1)

    idx = self.indexer
    cos_q, sin_q = idx.rotary_emb(hidden_states, position_ids=position_ids, layer_type=idx.rope_layer_type)
    block_bias = deepseek_v4_csa_block_bias(
        hidden_states,
        q_residual,
        position_ids,
        cos_w,
        sin_w,
        cos_q,
        sin_q,
        idx.kv_proj.weight,
        idx.gate_proj.weight,
        idx.position_bias,
        idx.kv_norm.weight,
        idx.q_b_proj.weight,
        idx.scorer.weights_proj.weight,
        compress_rate=int(self.compress_rate),
        index_n_heads=int(idx.num_heads),
        index_head_dim=int(idx.head_dim),
        index_topk=int(idx.index_topk),
        rms_norm_eps=float(idx.kv_norm.variance_epsilon),
    )
    return compressed_kv, block_bias


def _v4_grouped_linear_forward(self: DeepseekV4GroupedLinear, attn_out_bshd: torch.Tensor) -> torch.Tensor:
    return deepseek_v4_grouped_linear(attn_out_bshd, self.weight)


def _v4_attention_forward(
    self: DeepseekV4Attention,
    hidden_states: torch.Tensor,
    position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor],
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings[self.rope_layer_type]

    q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
    q = self.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
    q = self.q_b_norm(q)
    q = apply_v4_interleaved_rope(q, cos, sin)

    kv = self.kv_norm(self.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
    kv = apply_v4_interleaved_rope(kv, cos, sin)

    block_bias = None
    if self.compressor is not None:
        compressed_kv, block_bias = self.compressor(
            hidden_states, q_residual, position_ids, past_key_values, self.layer_idx
        )
        if compressed_kv.shape[2] > 0:
            kv = torch.cat((kv, compressed_kv), dim=2)

    if isinstance(attention_mask, torch.Tensor) and kv.shape[2] > attention_mask.shape[-1]:
        if block_bias is not None:
            attention_mask = torch.cat((attention_mask, block_bias.to(attention_mask.dtype)), dim=-1)
        else:
            attention_mask = F.pad(attention_mask, (0, kv.shape[2] - attention_mask.shape[-1]), value=0.0)

    dropout_p = 0.0 if not self.training else self.attention_dropout
    attn_output = deepseek_v4_sink_attn(
        q,
        kv,
        self.sinks,
        attention_mask,
        scaling=float(self.scaling),
        dropout_p=float(dropout_p),
        training=bool(self.training),
    )
    attn_output = apply_v4_interleaved_rope(attn_output, cos, -sin).transpose(1, 2).contiguous()
    grouped = self.o_a_proj(attn_output)
    output = self.o_b_proj(grouped)
    return output, None


def _make_v4_moe_forward(expand_moe_ops: bool, scoring_func: str):
    def _v4_moe_forward(
        self: DeepseekV4SparseMoeBlock,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        residual = hidden_states
        flat_hidden = hidden_states.view(-1, hidden_dim)
        gate = self.gate
        if self.is_hash:
            assert input_ids is not None, "DeepseekV4HashRouter requires input_ids"
            topk_weights, topk_indices = deepseek_v4_hash_route(
                flat_hidden,
                input_ids.reshape(-1),
                gate.weight,
                gate.tid2eid,
                top_k=int(gate.top_k),
                scoring_func=scoring_func,
                routed_scaling_factor=float(gate.routed_scaling_factor),
            )
        else:
            topk_weights, topk_indices = deepseek_v4_topk_route(
                flat_hidden,
                gate.weight,
                gate.e_score_correction_bias,
                top_k=int(gate.top_k),
                scoring_func=scoring_func,
                routed_scaling_factor=float(gate.routed_scaling_factor),
            )
        routed_out = _dispatch_routed_experts(
            flat_hidden, topk_weights, topk_indices, self.experts, expand_moe_ops=expand_moe_ops
        ).view(batch, seq_len, hidden_dim)
        return routed_out + self.shared_experts(residual)

    return _v4_moe_forward


# ============================================================================
# 4.6 DeepSeek-V4.1-Flash Rewrites (Engram + Single-Pass mHC + CSA2 + VL)
# ============================================================================

def _v41_ngram_hash_forward(
    self: DeepseekV41NgramHashState,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    return deepseek_engram_ngram_hash(
        input_ids,
        self.token_map,
        self.multipliers,
        self.primes,
        self.offsets,
        max_ngram_size=int(self.max_ngram_size),
        pad_id=int(self.pad_id),
        image_token_id=int(self.image_token_id),
    )


def _v41_engram_embed_forward(
    self: DeepseekV41EngramEmbedding,
    hash_ids: torch.Tensor,
) -> torch.Tensor:
    return deepseek_engram_lookup(
        hash_ids,
        self.weight,
        vocab_start_idx=0,
        vocab_end_idx=int(self.num_embeddings),
    )


def _v41_engram_forward(
    self: DeepseekV41Engram,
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
    gate = deepseek_v41_signed_sqrt_gate(dot, clamp_value=float(self.clamp_value))
    if engram_mask is not None:
        gate = torch.where(engram_mask.unsqueeze(-1), gate, torch.zeros_like(gate))
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


def _v41_block_hc_mixes(
    self: DeepseekV41Block,
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.flatten(2).float()
    rsqrt = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.norm_eps)
    mixes = F.linear(xf, hc_fn.float()) * rsqrt
    return deepseek_v41_hc_split_sinkhorn(
        mixes,
        hc_scale,
        hc_base,
        hc_mult=int(self.hc_mult),
        num_iters=int(self.hc_sinkhorn_iters),
        eps=float(self.hc_eps),
    )


def _v41_grouped_linear_forward(
    self: DeepseekV41GroupedLinear,
    attn_out_bshd: torch.Tensor,
) -> torch.Tensor:
    return deepseek_v4_grouped_linear(attn_out_bshd, self.weight)


def _v41_attention_forward(
    self: DeepseekV41Attention,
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
    local_sliding_mask = deepseek_v41_sliding_mask(x, window_size=int(self.window_size))

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
    q = apply_v4_interleaved_rope(q, cos, sin)

    kv = self.kv_norm(self.wkv(x)).unsqueeze(1)
    kv = apply_v4_interleaved_rope(kv, cos, sin)

    next_compress_kv = shared_compress_kv
    next_index_k = shared_index_k
    next_block_bias = shared_block_bias
    next_candidates = shared_candidates

    if self.compress_ratio > 0:
        ratio = int(self.compress_ratio)
        n_win = seqlen // ratio
        comp_pos = (torch.arange(n_win, device=x.device) * ratio).unsqueeze(0)
        cos_w, sin_w = self.rotary_emb(x, comp_pos, compressed=True)

        if self.is_kv_source:
            assert self.compressor is not None
            latent = self.compressor(x)
            if self.indexer is not None and self.indexer.owns_k:
                assert self.indexer.wk is not None and self.indexer.k_norm is not None
                next_index_k = deepseek_v41_index_k(
                    latent,
                    self.indexer.wk.weight,
                    self.indexer.k_norm.weight,
                    cos_w,
                    sin_w,
                    rms_norm_eps=float(self.indexer.k_norm.eps),
                )
            next_compress_kv = apply_v4_interleaved_rope(latent.unsqueeze(1), cos_w, sin_w)

        if self.is_index_source:
            assert self.indexer is not None and next_index_k is not None
            idx = self.indexer
            if idx.is_candidate_source:
                next_block_bias, next_candidates = deepseek_v41_csa2_candidate_source(
                    x,
                    qr,
                    next_index_k,
                    cos,
                    sin,
                    idx.wq_b.weight,
                    idx.weights_proj.weight,
                    compress_ratio=ratio,
                    index_topk=int(idx.index_topk),
                    index_n_heads=int(idx.n_heads),
                    index_head_dim=int(idx.index_head_dim),
                    candidate_block_size=int(idx.candidate_block_size),
                    candidate_topk_blocks=int(idx.candidate_topk_blocks),
                )
            elif idx.uses_candidates and next_candidates is not None:
                next_block_bias = deepseek_v41_csa2_candidate_index(
                    x,
                    qr,
                    next_index_k,
                    next_candidates,
                    cos,
                    sin,
                    idx.wq_b.weight,
                    idx.weights_proj.weight,
                    compress_ratio=ratio,
                    index_topk=int(idx.index_topk),
                    index_n_heads=int(idx.n_heads),
                    index_head_dim=int(idx.index_head_dim),
                )
            else:
                next_block_bias = deepseek_v41_csa2_block_bias(
                    x,
                    qr,
                    next_index_k,
                    cos,
                    sin,
                    idx.wq_b.weight,
                    idx.weights_proj.weight,
                    compress_ratio=ratio,
                    index_topk=int(idx.index_topk),
                    index_n_heads=int(idx.n_heads),
                    index_head_dim=int(idx.index_head_dim),
                )

        if next_compress_kv is not None and next_compress_kv.shape[2] > 0:
            kv = torch.cat((kv, next_compress_kv), dim=2)
            assert next_block_bias is not None
            full_mask = torch.cat((local_sliding_mask, next_block_bias), dim=-1)
        else:
            full_mask = local_sliding_mask
    else:
        full_mask = local_sliding_mask

    dropout_p = 0.0 if not self.training else float(self.attention_dropout)
    attn_out = deepseek_v4_sink_attn(
        q,
        kv,
        self.attn_sink,
        full_mask,
        scaling=float(self.scaling),
        dropout_p=dropout_p,
        training=self.training,
    )
    attn_out = apply_v4_interleaved_rope(attn_out, cos, -sin).transpose(1, 2).contiguous()
    out = self.wo_b(self.wo_a(attn_out))
    return out, next_compress_kv, next_index_k, next_block_bias, next_candidates


def _make_v41_moe_forward(expand_moe_ops: bool):
    def _v41_moe_forward(
        self: DeepseekV41MoE,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        flat_x = x.view(-1, dim)
        gate = self.gate
        if image_mask is not None and gate.bias_vl is not None:
            topk_weights, topk_indices = deepseek_v41_topk_route_vl(
                flat_x,
                image_mask.reshape(-1),
                gate.weight,
                gate.bias,
                gate.bias_vl,
                top_k=int(gate.top_k),
                gate_temp=float(gate.gate_temp),
                scoring_func=str(gate.scoring_func),
                routed_scaling_factor=float(gate.routed_scaling_factor),
                norm_topk_prob=bool(gate.norm_topk_prob),
            )
        else:
            topk_weights, topk_indices = deepseek_v41_topk_route(
                flat_x,
                gate.weight,
                gate.bias,
                top_k=int(gate.top_k),
                gate_temp=float(gate.gate_temp),
                scoring_func=str(gate.scoring_func),
                routed_scaling_factor=float(gate.routed_scaling_factor),
                norm_topk_prob=bool(gate.norm_topk_prob),
            )
        routed = _dispatch_routed_experts(
            flat_x,
            topk_weights,
            topk_indices,
            self.experts,
            expand_moe_ops=expand_moe_ops,
        ).view(bsz, seqlen, dim)
        return routed + self.shared_experts(x)

    return _v41_moe_forward


def _v41_aligner_forward(self: DeepseekV41Aligner, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
    """Replace `F.unfold` with pure `IRDimops` spatial block reshape (`[N, C, gh, r, gw, r]`)."""
    n_img, _, c_dim = x.shape
    r = int(self.downsample_ratio)
    chw = x.view(n_img, n_h, n_w, c_dim).permute(0, 3, 1, 2)
    pad_h = (-n_h) % r
    pad_w = (-n_w) % r
    if pad_h > 0 or pad_w > 0:
        chw = F.pad(chw, (0, pad_w, 0, pad_h))
    gh = (n_h + pad_h) // r
    gw = (n_w + pad_w) // r
    # Note: `F.unfold(chw, kernel_size=r, stride=r)` orders each `c_dim * r * r` patch column
    # with `(c_dim, r_h, r_w)` contiguous — exact match!
    unfolded = (
        chw.view(n_img, c_dim, gh, r, gw, r)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n_img * gh * gw, c_dim * r * r)
    )
    return self.w2(F.gelu(self.w1(unfolded)))


def _v41_merge_vision_rewritten(
    self: DeepseekV41FlashModel,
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
    return deepseek_v41_embed_scatter(
        h,
        vis_embeds,
        self.image_start,
        self.image_end,
        self.image_newline,
        token_types,
    )


def _v41_model_forward(
    self: DeepseekV41FlashModel,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor | None = None,
    token_types: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs: Any,
):
    from transformers.modeling_outputs import MoeModelOutputWithPast

    bsz, seqlen = input_ids.shape
    image_mask = None if token_types is None else (token_types >= 0)
    engram_mask = None if image_mask is None else (~image_mask)
    engram_hashes = self.engram_hash(input_ids) if self.engram_hash is not None else None

    h = self.embed_tokens(input_ids)
    if self.vision is not None and pixel_values is not None and token_types is not None:
        h = self._merge_vision_eager(h, pixel_values, token_types)

    h = h.unsqueeze(2).expand(bsz, seqlen, self.hc_mult, -1).contiguous()
    pre_mix = self.init_pre_mix.float().expand(bsz, seqlen, self.hc_mult)
    # Placeholder unused by `_v41_attention_forward` (which computes per-stage `local_sliding_mask`)
    dummy_sliding_mask = pre_mix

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
            sliding_mask=dummy_sliding_mask,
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


# ============================================================================
# 5. End-to-End CausalLM Wrapper (`sum / valid_count` Vocabulary-Parallel Loss)
# ============================================================================

class DeepseekCausalLMTaskWrapper(nn.Module):
    """Wraps any DeepSeek `*ForCausalLM` so end-to-end training uses sharded `sum / valid_count` CE."""

    def __init__(self, model: nn.Module, *, sum_ce_loss: bool = True, ignore_index: int = -100):
        super().__init__()
        self.model = model
        self.sum_ce_loss = sum_ce_loss
        self.ignore_index = ignore_index

    def forward(self, samples: dict[str, torch.Tensor]) -> torch.Tensor:
        extra_kwargs: dict[str, Any] = {"use_cache": False}
        if "pixel_values" in samples:
            extra_kwargs["pixel_values"] = samples["pixel_values"]
        if "token_types" in samples:
            extra_kwargs["token_types"] = samples["token_types"]
        if "position_ids" in samples:
            extra_kwargs["position_ids"] = samples["position_ids"]
        outputs = self.model(
            input_ids=samples["input_ids"],
            attention_mask=samples.get("attention_mask"),
            **extra_kwargs,
        )
        logits = outputs.logits
        labels = samples["labels"]

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        vocab_size = shift_logits.shape[-1]
        flat_logits = shift_logits.view(-1, vocab_size).float()
        flat_labels = shift_labels.view(-1)

        if not self.sum_ce_loss:
            return F.cross_entropy(flat_logits, flat_labels, ignore_index=self.ignore_index, reduction="mean")

        loss_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=self.ignore_index, reduction="sum")
        if "valid_token_count" in samples:
            denom = samples["valid_token_count"].to(dtype=loss_sum.dtype).sum()
        else:
            valid_mask = (flat_labels != self.ignore_index).to(dtype=loss_sum.dtype)
            denom = torch.clamp(valid_mask.sum(), min=1.0)
        return loss_sum / denom


# ============================================================================
# 6. Top-Level In-Memory Patch Entrypoint
# ============================================================================

def apply_deepseek_rewrites(
    model: nn.Module,
    config: RewriteConfig | None = None,
) -> dict[str, int]:
    """Patch a HuggingFace DeepSeek model (`V2`, `V2-Lite`, `V3`, `R1`, `V3.2`) in-memory."""
    cfg = config or RewriteConfig()
    counts = {
        "v2_rotary_modules": 0,
        "mla_attn_modules": 0,
        "dsa_indexer_modules": 0,
        "moe_blocks": 0,
        "decoupled_bias_linears": 0,
    }

    v2_moe_fn = _make_v2_moe_forward(cfg.expand_moe_ops)
    v3_moe_fn = _make_v3_moe_forward(cfg.expand_moe_ops)
    v4_scoring_func = str(getattr(getattr(model, "config", None), "scoring_func", "sqrtsoftplus"))
    v4_moe_fn = _make_v4_moe_forward(cfg.expand_moe_ops, v4_scoring_func)
    v41_moe_fn = _make_v41_moe_forward(cfg.expand_moe_ops)

    for module in model.modules():
        if isinstance(module, DeepseekV2RotaryEmbedding):
            module.forward = types.MethodType(_v2_rotary_forward, module)
            counts["v2_rotary_modules"] += 1
        elif isinstance(module, DeepseekV2Attention):
            module.forward = types.MethodType(_v2_attention_forward, module)
            counts["mla_attn_modules"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.o_proj):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV3Attention):
            module.forward = types.MethodType(_v3_attention_forward, module)
            counts["mla_attn_modules"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.o_proj):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV32Attention):
            module.forward = types.MethodType(_v32_attention_forward, module)
            # Match HF `@torch.no_grad()` semantics on `DeepseekV32Indexer`
            module.indexer.requires_grad_(False)
            counts["mla_attn_modules"] += 1
            counts["dsa_indexer_modules"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.o_proj):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV4UnweightedRMSNorm):
            module.forward = types.MethodType(_v4_unweighted_rms_norm_forward, module)
            counts["v4_unweighted_norms"] = counts.get("v4_unweighted_norms", 0) + 1
        elif isinstance(module, DeepseekV4HyperConnection):
            module.forward = types.MethodType(_v4_hyper_connection_forward, module)
            counts["v4_hyper_connections"] = counts.get("v4_hyper_connections", 0) + 1
        elif isinstance(module, DeepseekV4HCACompressor):
            module.forward = types.MethodType(_v4_hca_compressor_forward, module)
            counts["v4_hca_compressors"] = counts.get("v4_hca_compressors", 0) + 1
        elif isinstance(module, DeepseekV4CSACompressor):
            module.forward = types.MethodType(_v4_csa_compressor_forward, module)
            module.indexer.requires_grad_(False)
            counts["v4_csa_compressors"] = counts.get("v4_csa_compressors", 0) + 1
            counts["dsa_indexer_modules"] += 1
        elif isinstance(module, DeepseekV4GroupedLinear):
            module.forward = types.MethodType(_v4_grouped_linear_forward, module)
            counts["v4_grouped_linears"] = counts.get("v4_grouped_linears", 0) + 1
        elif isinstance(module, DeepseekV4Attention):
            module.forward = types.MethodType(_v4_attention_forward, module)
            counts["mla_attn_modules"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.o_b_proj):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV2Moe):
            module.forward = types.MethodType(v2_moe_fn, module)
            counts["moe_blocks"] += 1
        elif isinstance(module, (DeepseekV3MoE, DeepseekV32MoE)):
            module.forward = types.MethodType(v3_moe_fn, module)
            counts["moe_blocks"] += 1
        elif isinstance(module, DeepseekV4SparseMoeBlock):
            module.forward = types.MethodType(v4_moe_fn, module)
            counts["moe_blocks"] += 1
        elif isinstance(module, (DeepseekV2MLP, DeepseekV3MLP, DeepseekV32MLP, DeepseekV4MLP)):
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.down_proj):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV41FlashModel):
            module.forward = types.MethodType(_v41_model_forward, module)
            module._merge_vision_eager = types.MethodType(_v41_merge_vision_rewritten, module)
            counts["v41_models"] = counts.get("v41_models", 0) + 1
        elif isinstance(module, DeepseekV41NgramHashState):
            module.forward = types.MethodType(_v41_ngram_hash_forward, module)
            counts["v41_engram_hash_states"] = counts.get("v41_engram_hash_states", 0) + 1
        elif isinstance(module, DeepseekV41EngramEmbedding):
            module.forward = types.MethodType(_v41_engram_embed_forward, module)
            counts["v41_engram_embeddings"] = counts.get("v41_engram_embeddings", 0) + 1
        elif isinstance(module, DeepseekV41Engram):
            module.forward = types.MethodType(_v41_engram_forward, module)
            counts["v41_engrams"] = counts.get("v41_engrams", 0) + 1
        elif isinstance(module, DeepseekV41Block):
            module.hc_mixes = types.MethodType(_v41_block_hc_mixes, module)
            counts["v41_blocks"] = counts.get("v41_blocks", 0) + 1
        elif isinstance(module, DeepseekV41GroupedLinear):
            module.forward = types.MethodType(_v41_grouped_linear_forward, module)
            counts["v4_grouped_linears"] = counts.get("v4_grouped_linears", 0) + 1
        elif isinstance(module, DeepseekV41Attention):
            module.forward = types.MethodType(_v41_attention_forward, module)
            if module.indexer is not None:
                module.indexer.requires_grad_(False)
                counts["dsa_indexer_modules"] += 1
            counts["mla_attn_modules"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.wo_b):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV41MoE):
            module.forward = types.MethodType(v41_moe_fn, module)
            counts["moe_blocks"] += 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(
                module.shared_experts.down_proj
            ):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV41VisionAttention):
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.wo):
                counts["decoupled_bias_linears"] += 1
        elif isinstance(module, DeepseekV41Aligner):
            module.forward = types.MethodType(_v41_aligner_forward, module)
            counts["v41_aligners"] = counts.get("v41_aligners", 0) + 1
            if cfg.decouple_row_tp_bias and _patch_row_parallel_linear_bias(module.w2):
                counts["decoupled_bias_linears"] += 1

    return counts
