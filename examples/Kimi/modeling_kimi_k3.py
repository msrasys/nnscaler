# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pure-PyTorch HuggingFace-compatible reference model for Kimi-K3 & Kimi-K3.1-Pro.

Faithfully implements the official `moonshotai/Kimi-K3` (2.8T-A104B) and
`moonshotai/Kimi-K3.1-Pro` (2.8T-A104B + DSA) architectures for both:
  1. Differentiable CPU eager execution (golden numerical reference for parity tests).
  2. Instantaneous weightless `torch.device("meta")` instantiation for 2.8T compilation.

Key architectural mechanisms covered:
  - Hybrid 3:1 Kimi Delta Attention (`KimiK3DeltaAttention`, full-rank gate + `safe_gate`
    `gate_lower_bound=-5.0`) + Gated NoPE Multi-Latent Attention (`KimiK3MLAAttention`).
  - Kimi-K3.1-Pro DeepSeek Sparse Attention (`KimiK3DSAIndexer`, `dsa_config`).
  - Cross-layer Block Attention Residuals (`attn_res_block_size=12`) across all 93 layers
    plus final `output_attn_res`.
  - Trainable 3D LatentMoE (`896` routed experts, `top-16`, `7168 -> 3584 -> experts -> RMSNorm -> 7168`,
    2 shared experts) with bounded `SituAndMul(beta=4.0, linear_beta=25.0)` activation.
  - MoonViT-V2 3D Vision Tower (`wqkv` packed attention, 2D complex RoPE, `sd2_tpool`
    spatial-temporal merger) + `PatchMergerMLPV2` multimodal projector.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.kimi_linear.modeling_kimi_linear import (
    ACT2FN,
    chunk_kimi_delta_attention as _hf_chunk_kda,
)

_TORCH_CHUNK_KDA = inspect.unwrap(_hf_chunk_kda)


# ============================================================================
# 1. Configuration Classes (`KimiK3TextConfig`, `KimiK3VisionConfig`, `KimiK3Config`)
# ============================================================================

class KimiK3TextConfig(PretrainedConfig):
    model_type = "kimi_linear"

    def __init__(
        self,
        vocab_size: int = 163840,
        hidden_size: int = 7168,
        intermediate_size: int = 33792,
        num_hidden_layers: int = 93,
        num_attention_heads: int = 96,
        num_key_value_heads: int = 96,
        hidden_act: str = "situ",
        activation_situ_beta: float = 4.0,
        activation_situ_linear_beta: float | None = 25.0,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 262144,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        use_cache: bool = False,
        # MLA parameters
        q_lora_rank: int | None = 1536,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        mla_use_nope: bool = True,
        mla_use_output_gate: bool = True,
        attention_dropout: float = 0.0,
        # Hybrid KDA parameters
        linear_attn_config: dict[str, Any] | None = None,
        # LatentMoE parameters
        moe_intermediate_size: int = 3072,
        routed_expert_hidden_size: int | None = 3584,
        latent_moe_use_norm: bool = True,
        num_experts: int = 896,
        num_experts_per_token: int = 16,
        num_expert_group: int = 1,
        topk_group: int = 1,
        num_shared_experts: int = 2,
        first_k_dense_replace: int = 1,
        moe_renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        moe_router_activation_func: str = "sigmoid",
        # Block Attention Residuals
        attn_res_block_size: int = 12,
        # Optional Kimi-K3.1-Pro DSA config
        dsa_config: dict[str, Any] | None = None,
        pad_token_id: int = 0,
        bos_token_id: int = 163584,
        eos_token_id: int = 163585,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.use_cache = use_cache

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.mla_use_nope = mla_use_nope
        self.mla_use_output_gate = mla_use_output_gate
        self.attention_dropout = attention_dropout

        if linear_attn_config is None:
            full_attn_layers = [i for i in range(1, num_hidden_layers + 1) if i % 4 == 0 or i == num_hidden_layers]
            kda_layers = [i for i in range(1, num_hidden_layers + 1) if i not in full_attn_layers]
            linear_attn_config = {
                "full_attn_layers": full_attn_layers,
                "kda_layers": kda_layers,
                "num_heads": num_attention_heads,
                "head_dim": v_head_dim,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "gate_lower_bound": -5.0,
            }
        self.linear_attn_config = dict(linear_attn_config)

        self.moe_intermediate_size = moe_intermediate_size
        self.routed_expert_hidden_size = routed_expert_hidden_size
        self.latent_moe_use_norm = latent_moe_use_norm
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.num_shared_experts = num_shared_experts
        self.first_k_dense_replace = first_k_dense_replace
        self.moe_renormalize = moe_renormalize
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_router_activation_func = moe_router_activation_func
        self.attn_res_block_size = attn_res_block_size
        self.dsa_config = dict(dsa_config) if dsa_config is not None else None

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def is_kda_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.linear_attn_config.get("kda_layers", [])

    def is_dsa_layer(self, layer_idx: int) -> bool:
        if self.dsa_config is None:
            return False
        dsa_layers = self.dsa_config.get("dsa_layers")
        if dsa_layers is None:
            return not self.is_kda_layer(layer_idx)
        return (layer_idx + 1) in dsa_layers


class KimiK3VisionConfig(PretrainedConfig):
    model_type = "moonvit3d"

    def __init__(
        self,
        hidden_size: int = 1024,
        qkv_hidden_size: int = 1536,
        intermediate_size: int = 4096,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 12,
        patch_size: int = 14,
        init_pos_emb_height: int = 64,
        init_pos_emb_width: int = 64,
        init_pos_emb_time: int = 4,
        pos_emb_type: str = "divided_fixed",
        pos_emb_interpolation_mode: str = "bicubic",
        merge_kernel_size: list[int] | tuple[int, int] = (2, 2),
        merge_type: str = "sd2_tpool",
        mm_projector_type: str = "patch_merger_mlp_v2",
        projector_ln_eps: float = 1e-5,
        attn_bias: bool = True,
        linear_bias: bool = True,
        patch_embed_proj_bias: bool = True,
        norm_type: str = "layernorm",
        rope_max_height: int = 512,
        rope_max_width: int = 512,
        rope_theta: float = 10000.0,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = hidden_size
        self.qkv_hidden_size = qkv_hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        self.init_pos_emb_height = init_pos_emb_height
        self.init_pos_emb_width = init_pos_emb_width
        self.init_pos_emb_time = init_pos_emb_time
        self.pos_emb_type = pos_emb_type
        self.pos_emb_interpolation_mode = pos_emb_interpolation_mode
        self.merge_kernel_size = list(merge_kernel_size)
        self.merge_type = merge_type
        self.mm_projector_type = mm_projector_type
        self.projector_ln_eps = projector_ln_eps
        self.attn_bias = attn_bias
        self.linear_bias = linear_bias
        self.patch_embed_proj_bias = patch_embed_proj_bias
        self.norm_type = norm_type
        self.rope_max_height = rope_max_height
        self.rope_max_width = rope_max_width
        self.rope_theta = rope_theta
        super().__init__(**kwargs)


class KimiK3Config(PretrainedConfig):
    model_type = "kimi_k3"

    def __init__(
        self,
        text_config: KimiK3TextConfig | dict[str, Any] | None = None,
        vision_config: KimiK3VisionConfig | dict[str, Any] | None = None,
        media_placeholder_token_id: int = 163605,
        image_token_id: int | None = None,
        ignore_index: int = -100,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = KimiK3TextConfig(**text_config)
        elif text_config is None:
            text_config = KimiK3TextConfig()
        if isinstance(vision_config, dict):
            vision_config = KimiK3VisionConfig(**vision_config)
        elif vision_config is None:
            vision_config = KimiK3VisionConfig()

        self.text_config = text_config
        self.vision_config = vision_config
        self.media_placeholder_token_id = media_placeholder_token_id
        self.image_token_id = media_placeholder_token_id if image_token_id is None else image_token_id
        self.ignore_index = ignore_index
        self.use_cache = use_cache
        self.mm_hidden_size = vision_config.hidden_size
        self.merge_kernel_size = list(vision_config.merge_kernel_size)
        self.projector_ln_eps = vision_config.projector_ln_eps
        self.hidden_size = text_config.hidden_size
        super().__init__(**kwargs)


# ============================================================================
# 2. Core Norms, SiTU Activation, MLP, and Trainable 3D LatentMoE
# ============================================================================

class KimiK3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


class KimiK3RMSNormGated(nn.Module):
    """Head-local gated RMSNorm (`FusedRMSNormGated(..., activation='sigmoid')`)."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x = hidden_states.float()
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        out = norm_x * self.weight.float() * torch.sigmoid(gate.float())
        return out.to(orig_dtype)


class SituAndMul(nn.Module):
    """Bounded SiTU gated activation (`modeling_kimi_linear.py:55-71`)."""

    def __init__(self, beta: float = 4.0, linear_beta: float | None = 25.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.linear_beta = float(linear_beta) if linear_beta is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        a, b = xf.chunk(2, dim=-1)
        situ_a = self.beta * torch.tanh(a / self.beta) * torch.sigmoid(a)
        if self.linear_beta is not None:
            b = self.linear_beta * torch.tanh(b / self.linear_beta)
        return (situ_a * b).to(orig_dtype)


class KimiK3MLP(nn.Module):
    def __init__(
        self,
        config: KimiK3TextConfig,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        if config.hidden_act == "situ":
            self.act_fn: nn.Module = SituAndMul(
                beta=config.activation_situ_beta,
                linear_beta=config.activation_situ_linear_beta,
            )
        else:
            self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.hidden_act == "situ":
            gate_up = torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1)
            return self.down_proj(self.act_fn(gate_up))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class KimiK3Experts(nn.Module):
    """3D parameter container for routed experts (`[E, 2*M, H_lat]` and `[E, H_lat, M]`)."""

    def __init__(self, config: KimiK3TextConfig, moe_hidden_size: int) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = moe_hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.hidden_act = config.hidden_act
        self.situ_beta = float(config.activation_situ_beta)
        self.situ_linear_beta = (
            float(config.activation_situ_linear_beta)
            if config.activation_situ_linear_beta is not None
            else 0.0
        )
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        if not self.gate_up_proj.is_meta:
            nn.init.normal_(self.gate_up_proj, mean=0.0, std=config.initializer_range)
            nn.init.normal_(self.down_proj, mean=0.0, std=config.initializer_range)
        self.situ = SituAndMul(
            beta=config.activation_situ_beta,
            linear_beta=config.activation_situ_linear_beta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index.long(), num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            current_state = hidden_states[token_idx]
            gate_up = F.linear(current_state, self.gate_up_proj[expert_idx])
            if self.hidden_act == "situ":
                act = self.situ(gate_up)
            else:
                g, u = gate_up.chunk(2, dim=-1)
                act = ACT2FN[self.hidden_act](g) * u
            out = F.linear(act, self.down_proj[expert_idx])
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states = final_hidden_states.index_add(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


class KimiK3MoEGate(nn.Module):
    def __init__(self, config: KimiK3TextConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_token
        self.num_experts = config.num_experts
        self.num_group = config.num_expert_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.moe_renormalize
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.moe_router_activation_func
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))
        if not self.weight.is_meta:
            nn.init.normal_(self.weight, mean=0.0, std=config.initializer_range)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(flat.float(), self.weight.float())
        scores = logits.sigmoid() if self.scoring_func == "sigmoid" else logits.softmax(dim=-1)
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.num_group > 1 and self.num_group > self.topk_group:
            group_scores = (
                scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores).scatter(1, group_idx, 1.0)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.num_group, self.num_experts // self.num_group)
                .reshape(-1, self.num_experts)
            )
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)
        topk_weight = scores.gather(1, topk_idx)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight


class KimiK3SparseMoeBlock(nn.Module):
    """Trainable LatentMoE block (`7168 -> 3584 -> 3D experts -> RMSNorm -> 7168 + shared`)."""

    def __init__(self, config: KimiK3TextConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.use_latent_moe = config.routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            int(config.routed_expert_hidden_size)
            if self.use_latent_moe
            else config.hidden_size
        )
        self.latent_moe_use_norm = bool(config.latent_moe_use_norm)

        self.gate = KimiK3MoEGate(config)
        self.experts = KimiK3Experts(config, self.moe_hidden_size)
        if config.num_shared_experts:
            self.shared_experts: nn.Module | None = KimiK3MLP(
                config,
                intermediate_size=config.moe_intermediate_size * config.num_shared_experts,
            )
        else:
            self.shared_experts = None

        if self.use_latent_moe:
            self.routed_expert_down_proj = nn.Linear(
                config.hidden_size, self.moe_hidden_size, bias=False
            )
            self.routed_expert_up_proj = nn.Linear(
                self.moe_hidden_size, config.hidden_size, bias=False
            )
            if self.latent_moe_use_norm:
                self.routed_expert_norm = KimiK3RMSNorm(
                    self.moe_hidden_size, eps=config.rms_norm_eps
                )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        if self.use_latent_moe:
            flat = self.routed_expert_down_proj(flat)
        y = self.experts(flat, topk_idx, topk_weight)
        if self.use_latent_moe:
            if self.latent_moe_use_norm:
                y = self.routed_expert_norm(y)
            y = self.routed_expert_up_proj(y)
        y = y.view(*orig_shape)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


# ============================================================================
# 3. Kimi-K3 KDA & Gated NoPE-MLA (+ Kimi-K3.1-Pro DSA Indexer)
# ============================================================================

class KimiK3DSAIndexer(nn.Module):
    """Kimi-K3.1-Pro NoPE DSA Lightning Indexer (`self_attn.indexer`)."""

    def __init__(self, config: KimiK3TextConfig) -> None:
        super().__init__()
        dsa = config.dsa_config or {}
        self.index_num_heads = int(dsa.get("index_num_heads", 32))
        self.index_head_dim = int(dsa.get("index_head_dim", 128))
        self.index_topk = int(dsa.get("index_topk", 2048))
        self.index_skip_topk_offset = int(dsa.get("index_skip_topk_offset", 1))
        q_in = config.q_lora_rank if config.q_lora_rank is not None else config.hidden_size
        self.wq_b = nn.Linear(q_in, self.index_num_heads * self.index_head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.index_head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.index_head_dim, eps=1e-5)
        self.weights_proj = nn.Linear(config.hidden_size, self.index_num_heads, bias=False)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        attention_mask_2d: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        min_val = torch.finfo(dtype).min
        idx = torch.arange(seq_len, device=hidden_states.device)
        causal_allow = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0) & attention_mask_2d.to(
            torch.bool
        ).unsqueeze(1)
        if seq_len <= self.index_topk:
            mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=hidden_states.device)
            return mask.masked_fill(~causal_allow.unsqueeze(1), min_val)

        q_idx = F.linear(q_c.float(), self.wq_b.weight.float()).view(
            bsz, seq_len, self.index_num_heads, self.index_head_dim
        )
        k_idx = F.layer_norm(
            F.linear(hidden_states.float(), self.wk.weight.float()),
            (self.index_head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        )
        w_idx = F.linear(hidden_states.float(), self.weights_proj.weight.float()) * (
            self.index_num_heads ** -0.5
        )
        scores = (
            F.relu(torch.einsum("bshd,btd->bsht", q_idx, k_idx))
            * w_idx.unsqueeze(-1)
            * (self.index_head_dim ** -0.5)
        ).sum(dim=2)
        scores = scores.masked_fill(~causal_allow, float("-inf"))
        if self.index_skip_topk_offset > 0:
            local_band = (idx.unsqueeze(1) - idx.unsqueeze(0) < self.index_skip_topk_offset) & (
                idx.unsqueeze(0) <= idx.unsqueeze(1)
            )
            scores = torch.where(local_band.unsqueeze(0), torch.full_like(scores, 1e9), scores)
        topk_idx = torch.topk(scores, k=min(self.index_topk, seq_len), dim=-1, sorted=False).indices
        sparse_mask = torch.full((bsz, seq_len, seq_len), min_val, dtype=dtype, device=hidden_states.device)
        sparse_mask.scatter_(-1, topk_idx, 0.0)
        sparse_mask = sparse_mask.masked_fill(~causal_allow, min_val)
        return sparse_mask.unsqueeze(1)


class KimiK3MLAAttention(nn.Module):
    """Gated NoPE Multi-Latent Attention (`mla_use_nope=True, mla_use_output_gate=True`)."""

    def __init__(self, config: KimiK3TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.q_head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.use_output_gate = bool(config.mla_use_output_gate)

        if self.q_lora_rank is not None:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = KimiK3RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        else:
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.q_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = KimiK3RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

        self.indexer: KimiK3DSAIndexer | None = (
            KimiK3DSAIndexer(config) if config.is_dsa_layer(layer_idx) else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if self.q_lora_rank is not None:
            q_c = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_states = self.q_b_proj(q_c)
        else:
            q_c = hidden_states
            q_states = self.q_proj(hidden_states)
        query_states = q_states.view(bsz, seq_len, self.num_heads, self.q_head_dim).transpose(1, 2)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_proj = self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(
            bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)
        k_nope, value_states = torch.split(kv_proj, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot_exp = k_rot.view(bsz, 1, seq_len, self.qk_rope_head_dim).expand(-1, self.num_heads, -1, -1)
        key_states = torch.cat([k_nope, k_rot_exp], dim=-1)

        if attention_mask is None:
            mask_2d = torch.ones((bsz, seq_len), dtype=torch.long, device=hidden_states.device)
        else:
            mask_2d = attention_mask

        if self.indexer is not None:
            attn_mask_4d = self.indexer(hidden_states, q_c, mask_2d)
        else:
            idx = torch.arange(seq_len, device=hidden_states.device)
            allow = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0) & mask_2d.to(torch.bool).unsqueeze(1)
            attn_mask_4d = torch.zeros(
                (bsz, 1, seq_len, seq_len), dtype=hidden_states.dtype, device=hidden_states.device
            ).masked_fill(~allow.unsqueeze(1), torch.finfo(hidden_states.dtype).min)

        attn_out = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attn_mask_4d,
            dropout_p=0.0 if not self.training else float(self.attention_dropout),
            scale=self.scaling,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        if self.use_output_gate:
            attn_out = attn_out * torch.sigmoid(self.g_proj(hidden_states))
        return self.o_proj(attn_out)


class KimiK3DeltaAttention(nn.Module):
    """Kimi-K3 Delta Attention (`use_full_rank_gate=True`, `gate_lower_bound=-5.0`)."""

    def __init__(self, config: KimiK3TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        la_cfg = config.linear_attn_config
        self.hidden_size = config.hidden_size
        self.num_heads = int(la_cfg["num_heads"])
        self.head_dim = int(la_cfg["head_dim"])
        self.conv_kernel_size = int(la_cfg.get("short_conv_kernel_size", 4))
        self.conv_activation = str(la_cfg.get("short_conv_activation", "silu"))
        self.use_qk_l2norm_in_kernel = bool(la_cfg.get("use_qk_l2norm_in_kernel", True))
        self.use_full_rank_gate = bool(la_cfg.get("use_full_rank_gate", True))
        self.gate_lower_bound: float | None = la_cfg.get("gate_lower_bound", -5.0)
        projection_size = self.num_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, projection_size, bias=False)

        self.q_conv1d = nn.Conv1d(
            projection_size, projection_size, kernel_size=self.conv_kernel_size, groups=projection_size, bias=False
        )
        self.k_conv1d = nn.Conv1d(
            projection_size, projection_size, kernel_size=self.conv_kernel_size, groups=projection_size, bias=False
        )
        self.v_conv1d = nn.Conv1d(
            projection_size, projection_size, kernel_size=self.conv_kernel_size, groups=projection_size, bias=False
        )

        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(projection_size))
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))
        if not self.A_log.is_meta:
            with torch.no_grad():
                self.A_log.copy_(torch.log(torch.empty(self.num_heads).uniform_(1.0, 16.0)))

        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        if self.use_full_rank_gate:
            self.g_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        else:
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)

        self.o_norm = KimiK3RMSNormGated(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def _causal_depthwise_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        y = F.conv1d(x.transpose(1, 2), conv.weight, None, stride=1, padding=self.conv_kernel_size - 1, groups=channels)
        y = y[..., :seq_len]
        if self.conv_activation == "silu":
            y = F.silu(y)
        elif self.conv_activation != "identity":
            y = ACT2FN[self.conv_activation](y)
        return y.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)
        bsz, seq_len, _ = hidden_states.shape
        q = self._causal_depthwise_conv(self.q_proj(hidden_states), self.q_conv1d).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        k = self._causal_depthwise_conv(self.k_proj(hidden_states), self.k_conv1d).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        v = self._causal_depthwise_conv(self.v_proj(hidden_states), self.v_conv1d).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )

        f_out = self.f_b_proj(self.f_a_proj(hidden_states)).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        g_pre = f_out.float() + self.dt_bias.float().view(1, 1, self.num_heads, self.head_dim)
        decay = torch.exp(self.A_log.float().view(1, 1, self.num_heads, 1))
        if self.gate_lower_bound is not None:
            g = float(self.gate_lower_bound) * torch.sigmoid(decay * g_pre)
        else:
            sp = torch.where(g_pre > 20.0, g_pre, F.softplus(g_pre))
            g = -decay * sp

        beta = torch.sigmoid(self.b_proj(hidden_states).float())
        o, _ = _TORCH_CHUNK_KDA(
            q,
            k,
            v,
            g,
            beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=self.use_qk_l2norm_in_kernel,
        )
        o = o.to(v.dtype)

        if self.use_full_rank_gate:
            gate = self.g_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        else:
            gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(bsz, seq_len, self.num_heads, self.head_dim)

        out = self.o_norm(o, gate).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


# ============================================================================
# 4. Decoder Layer & Text Model with Cross-Layer Block Attention Residuals
# ============================================================================

def _eager_apply_attn_res(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    res_proj: nn.Linear,
    res_norm: KimiK3RMSNorm,
) -> torch.Tensor:
    v = torch.cat([block_residual, prefix_sum.unsqueeze(2)], dim=2)
    v_float = v.float()
    k = v_float * torch.rsqrt(v_float.pow(2).mean(-1, keepdim=True) + res_norm.variance_epsilon)
    score_weight = res_norm.weight.float() * res_proj.weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = torch.softmax(scores, dim=-1).unsqueeze(-2)
    out = torch.matmul(probs, v_float).squeeze(-2)
    return out.to(v.dtype)


class KimiK3DecoderLayer(nn.Module):
    def __init__(self, config: KimiK3TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attn_res_block_size = config.attn_res_block_size

        if config.is_kda_layer(layer_idx):
            self.self_attn: nn.Module = KimiK3DeltaAttention(config, layer_idx)
        else:
            self.self_attn = KimiK3MLAAttention(config, layer_idx)

        if layer_idx < config.first_k_dense_replace:
            self.mlp: nn.Module = KimiK3MLP(config)
        else:
            self.mlp = KimiK3SparseMoeBlock(config)

        self.input_layernorm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.self_attention_res_norm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attention_res_proj = nn.Linear(config.hidden_size, 1, bias=False)
        self.mlp_res_norm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp_res_proj = nn.Linear(config.hidden_size, 1, bias=False)

        # Layer 0 skips `self_attention_res` when `block_residual is None` in official Kimi-K3.
        if layer_idx == 0:
            self.self_attention_res_norm.requires_grad_(False)
            self.self_attention_res_proj.requires_grad_(False)

    def forward(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if block_residual is not None:
            hidden_states = _eager_apply_attn_res(
                prefix_sum, block_residual, self.self_attention_res_proj, self.self_attention_res_norm
            )
        else:
            hidden_states = prefix_sum

        if self.layer_idx % self.attn_res_block_size == 0:
            if block_residual is None:
                block_residual = prefix_sum.unsqueeze(2)
            else:
                block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(2)], dim=2)
            prefix_sum = None

        attn_out = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        prefix_sum = attn_out if prefix_sum is None else prefix_sum + attn_out

        hidden_states = _eager_apply_attn_res(
            prefix_sum, block_residual, self.mlp_res_proj, self.mlp_res_norm
        )
        mlp_out = self.mlp(self.post_attention_layernorm(hidden_states))
        prefix_sum = prefix_sum + mlp_out
        return prefix_sum, block_residual


class KimiK3TextModel(nn.Module):
    def __init__(self, config: KimiK3TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [KimiK3DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self.output_attn_res_norm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_attn_res_proj = nn.Linear(config.hidden_size, 1, bias=False)
        self.norm = KimiK3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        prefix_sum = inputs_embeds
        block_residual: torch.Tensor | None = None
        for layer in self.layers:
            prefix_sum, block_residual = layer(prefix_sum, block_residual, attention_mask=attention_mask)

        assert block_residual is not None
        hidden_states = _eager_apply_attn_res(
            prefix_sum, block_residual, self.output_attn_res_proj, self.output_attn_res_norm
        )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class KimiK3ForCausalLM(nn.Module):
    def __init__(self, config: KimiK3TextConfig) -> None:
        super().__init__()
        self.config = config
        self.model = KimiK3TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._init_non_meta_weights()

    def _init_non_meta_weights(self) -> None:
        std = self.config.initializer_range
        for m in self.modules():
            if isinstance(m, nn.Linear) and not m.weight.is_meta:
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding) and not m.weight.is_meta:
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Conv1d) and not m.weight.is_meta:
                nn.init.normal_(m.weight, mean=0.0, std=std)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        return CausalLMOutputWithPast(logits=logits)


# ============================================================================
# 5. MoonViT-V2 3D Vision Tower + `PatchMergerMLPV2` + Multimodal Model
# ============================================================================

class Learnable2DInterpPosEmbDividedFixed(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        num_frames: int,
        dim: int,
        interpolation_mode: str = "bicubic",
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.time_weight = nn.Parameter(torch.empty(num_frames, 1, dim))
        if not self.weight.is_meta:
            nn.init.normal_(self.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.time_weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        pos_embs = []
        for t, h, w in grid_thws.tolist():
            if (h, w) == (self.height, self.width):
                pos_emb_2d = self.weight.flatten(0, 1)
            else:
                pos_emb_2d = (
                    F.interpolate(
                        self.weight.permute(2, 0, 1).unsqueeze(0).float(),
                        size=(h, w),
                        mode=self.interpolation_mode,
                        align_corners=False,
                    )
                    .squeeze(0)
                    .permute(1, 2, 0)
                    .reshape(-1, self.dim)
                    .to(self.weight.dtype)
                )
            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                pos_emb_t = (
                    F.interpolate(
                        self.time_weight.permute(1, 2, 0).float(),
                        size=(t,),
                        mode="linear",
                        align_corners=False,
                    )
                    .transpose(0, 2)
                    .reshape(t, self.dim)
                    .to(self.time_weight.dtype)
                )
                pos_emb_3d = (pos_emb_2d.unsqueeze(0) + pos_emb_t.unsqueeze(1)).reshape(-1, self.dim)
            pos_embs.append(pos_emb_3d)
        anchor = (self.weight[:0].sum() + self.time_weight[:0].sum()).to(x.dtype)
        return x + anchor + torch.cat(pos_embs, dim=0).to(x.dtype)


class MoonVision3dPatchEmbed(nn.Module):
    def __init__(self, config: KimiK3VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.out_dim = config.hidden_size
        self.proj = nn.Conv2d(
            3,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=config.patch_embed_proj_bias,
        )
        self.pos_emb = Learnable2DInterpPosEmbDividedFixed(
            height=config.init_pos_emb_height,
            width=config.init_pos_emb_width,
            num_frames=config.init_pos_emb_time,
            dim=config.hidden_size,
            interpolation_mode=config.pos_emb_interpolation_mode,
        )

    def forward(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        x = self.proj(pixel_values).view(pixel_values.size(0), self.out_dim)
        return self.pos_emb(x, grid_thws)


class MoonViTMLP2(nn.Module):
    def __init__(self, hidden_dim: int, mlp_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.fc0 = nn.Linear(hidden_dim, mlp_dim, bias=bias)
        self.fc1 = nn.Linear(mlp_dim, hidden_dim, bias=bias)
        self.activation = ACT2FN["gelu_pytorch_tanh"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.activation(self.fc0(x)))


def _eager_rope_freqs_cis(
    grid_thws: torch.Tensor,
    head_dim: int,
    max_height: int,
    max_width: int,
    device: torch.device,
    theta_base: float = 10000.0,
) -> torch.Tensor:
    freqs = 1.0 / (theta_base ** (torch.arange(0, head_dim, 4, device=device, dtype=torch.float32)[: (head_dim // 4)] / head_dim))
    flat_pos = torch.arange(0, max_height * max_width, device=device, dtype=torch.float32)
    x_pos = flat_pos % max_width
    y_pos = flat_pos // max_width
    angles_grid = torch.cat(
        [torch.outer(x_pos, freqs).unsqueeze(-1), torch.outer(y_pos, freqs).unsqueeze(-1)], dim=-1
    ).reshape(max_height, max_width, head_dim // 2)
    grid_cis = torch.polar(torch.ones_like(angles_grid), angles_grid)
    pieces = [
        grid_cis[:h, :w].reshape(1, h * w, -1).expand(t, -1, -1).reshape(t * h * w, -1)
        for t, h, w in grid_thws.tolist()
    ]
    return torch.cat(pieces, dim=0)


def _eager_apply_complex_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = freqs_cis.unsqueeze(-2)
    xq_c = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_c = torch.view_as_complex(xk.float().view(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_c * freqs).flatten(-2).type_as(xq)
    xk_out = torch.view_as_real(xk_c * freqs).flatten(-2).type_as(xk)
    return xq_out, xk_out


class MoonViTEncoderLayer(nn.Module):
    def __init__(self, config: KimiK3VisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_dim = config.hidden_size
        self.qkv_hidden_size = config.qkv_hidden_size
        self.hidden_size_per_attention_head = self.qkv_hidden_size // self.num_heads
        self.scaling = self.hidden_size_per_attention_head ** -0.5

        self.norm0 = nn.LayerNorm(self.hidden_dim) if config.norm_type == "layernorm" else KimiK3RMSNorm(self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim) if config.norm_type == "layernorm" else KimiK3RMSNorm(self.hidden_dim)
        self.wqkv = nn.Linear(self.hidden_dim, self.qkv_hidden_size * 3, bias=config.attn_bias)
        self.wo = nn.Linear(self.qkv_hidden_size, self.hidden_dim, bias=config.attn_bias)
        self.mlp = MoonViTMLP2(self.hidden_dim, config.intermediate_size, bias=config.linear_bias)
        self._wqkv_head_grouped = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.norm0(hidden_states)
        xqkv = self.wqkv(x).view(x.shape[0], 3, self.num_heads, self.hidden_size_per_attention_head)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)
        xq, xk = _eager_apply_complex_rope(xq, xk, rope_freqs_cis)

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        outs = []
        for q_c, k_c, v_c in zip(
            torch.split(xq, lengths, dim=0),
            torch.split(xk, lengths, dim=0),
            torch.split(xv, lengths, dim=0),
        ):
            o_c = F.scaled_dot_product_attention(
                q_c.unsqueeze(0).transpose(1, 2),
                k_c.unsqueeze(0).transpose(1, 2),
                v_c.unsqueeze(0).transpose(1, 2),
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
            )
            outs.append(o_c.transpose(1, 2).reshape(q_c.shape[0], -1))
        attn_out = self.wo(torch.cat(outs, dim=0))
        hidden_states = residual + attn_out
        hidden_states = hidden_states + self.mlp(self.norm1(hidden_states))
        return hidden_states


class MoonViT3dEncoder(nn.Module):
    def __init__(self, config: KimiK3VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.qkv_hidden_size // config.num_attention_heads
        self.blocks = nn.ModuleList(
            [MoonViTEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.final_layernorm = (
            nn.LayerNorm(config.hidden_size)
            if config.norm_type == "layernorm"
            else KimiK3RMSNorm(config.hidden_size)
        )

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        freqs_cis = _eager_rope_freqs_cis(
            grid_thws,
            head_dim=self.head_dim,
            max_height=self.config.rope_max_height,
            max_width=self.config.rope_max_width,
            device=hidden_states.device,
            theta_base=float(self.config.rope_theta),
        )
        lengths = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=hidden_states.device),
                (grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2]).to(torch.int32),
            ],
            dim=0,
        )
        cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, freqs_cis)
        return self.final_layernorm(hidden_states)


class MoonViT3dModel(nn.Module):
    def __init__(self, config: KimiK3VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.merge_kernel_size = tuple(config.merge_kernel_size)
        self.patch_embed = MoonVision3dPatchEmbed(config)
        self.encoder = MoonViT3dEncoder(config)

    def forward(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> list[torch.Tensor]:
        hidden_states = self.patch_embed(pixel_values, grid_thws)
        hidden_states = self.encoder(hidden_states, grid_thws)
        d_model = hidden_states.size(-1)
        kh, kw = self.merge_kernel_size
        outputs = []
        pre_sum = 0
        for t, h, w in grid_thws.tolist():
            seq = hidden_states[pre_sum : pre_sum + t * h * w]
            nh, nw = h // kh, w // kw
            reshaped = seq.view(t, nh, kh, nw, kw, d_model).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
            outputs.append(reshaped.view(nh * nw, kh * kw, d_model))
            pre_sum += t * h * w
        return outputs


class PatchMergerMLPV2(nn.Module):
    def __init__(self, config: KimiK3Config) -> None:
        super().__init__()
        eps = config.projector_ln_eps
        self.in_hidden_size = config.mm_hidden_size * (
            config.merge_kernel_size[0] * config.merge_kernel_size[1]
        )
        self.proj = nn.Sequential(
            nn.Linear(self.in_hidden_size, self.in_hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(self.in_hidden_size, config.hidden_size, bias=False),
        )
        self.post_norm = KimiK3RMSNorm(config.hidden_size, eps=eps)

    def forward(self, x: list[torch.Tensor] | torch.Tensor) -> list[torch.Tensor] | torch.Tensor:
        if isinstance(x, (list, tuple)):
            lengths = [item.shape[0] for item in x]
            cat_x = torch.cat([item.view(item.shape[0], -1) for item in x], dim=0)
            out = self.post_norm(self.proj(cat_x))
            return list(torch.split(out, lengths, dim=0))
        return self.post_norm(self.proj(x))


class KimiK3ForConditionalGeneration(nn.Module):
    def __init__(self, config: KimiK3Config) -> None:
        super().__init__()
        self.config = config
        self.vision_tower = MoonViT3dModel(config.vision_config)
        self.multi_modal_projector = PatchMergerMLPV2(config)
        self.language_model = KimiK3ForCausalLM(config.text_config)
        self._init_vision_non_meta_weights()

    def _init_vision_non_meta_weights(self) -> None:
        std = self.config.text_config.initializer_range
        for name, m in self.named_modules():
            if name.startswith("language_model"):
                continue
            if isinstance(m, (nn.Linear, nn.Conv2d)) and not m.weight.is_meta:
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.get_input_embeddings()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        if inputs_embeds is None:
            placeholder_id = self.config.media_placeholder_token_id
            safe_ids = torch.where(input_ids == placeholder_id, 0, input_ids)
            inputs_embeds = self.get_input_embeddings()(safe_ids)

        if pixel_values is not None and image_grid_thw is not None and pixel_values.size(0) > 0:
            merged_chunks = self.vision_tower(pixel_values, image_grid_thw)
            proj_chunks = self.multi_modal_projector(merged_chunks)
            image_embeds = (
                torch.cat(proj_chunks, dim=0)
                if isinstance(proj_chunks, (list, tuple))
                else proj_chunks
            )
            flat_embeds = inputs_embeds.view(-1, inputs_embeds.shape[-1]).clone()
            mask = input_ids.view(-1) == self.config.media_placeholder_token_id
            flat_embeds[mask] = image_embeds.to(flat_embeds.dtype)
            inputs_embeds = flat_embeds.view_as(inputs_embeds)

        return self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
