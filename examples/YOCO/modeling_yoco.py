"""Reference PyTorch/HuggingFace-style implementation of the YOCO model family.

Covers all 6 official YOCO architectures verified in TrainVerify_Lean_dev:
- Dense YOCO: yoco-1.3b, yoco-2b, yoco-3b (with headwise_glu), yoco-8b
- Sparse MoE YOCO: yoco-moe-a0.4b, yoco-moe-a2b

Architecture summary (num_hidden_layers = num_self_layers + num_cross_layers):
1. Self-Decoder stack (layers 0 .. num_self_layers - 1):
   - Causal sliding-window GQA with RoPE, optional per-head QK RMSNorm, and optional
     headwise sigmoid output gate (`headwise_glu`).
   - Clamped SwiGLU FFN (`swiglu_limit`) or L2-norm-routed Sparse MoE + gated shared expert.
2. Shared KV Cache boundary ("You Only Cache Once"):
   - Single `kv_norm` + `cross_k_proj` / `cross_v_proj` computed once from the final
     Self-Decoder hidden state (NoPE, sequential token order).
3. Cross-Decoder stack (layers num_self_layers .. num_hidden_layers - 1):
   - Query-only projections (`q_proj`, optional `gate_proj`, `o_proj`) attending to the
     shared `(k_global, v_global)` cache with full causal masking, allowing asymmetric
     `num_cross_attention_heads` (e.g. 2x query heads in dense YOCO models).
   - Clamped SwiGLU FFN or Sparse MoE + gated shared expert.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN


class YOCOConfig(PretrainedConfig):
    model_type = "yoco"

    def __init__(
        self,
        vocab_size: int = 154880,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 28,
        num_self_layers: int | None = None,
        num_attention_heads: int = 16,
        num_cross_attention_heads: int | None = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        sliding_window: int = 512,
        qk_norm: bool = True,
        headwise_glu: bool = False,
        hidden_act: str = "silu",
        attention_dropout: float = 0.0,
        swiglu_limit: float | None = 10.0,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        # Sparse MoE fields (None / 0 => dense model)
        num_experts: int | None = None,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        use_shared_expert_gate: bool = True,
        norm_topk_prob: bool = True,
        router_norm_eps: float = 1e-6,
        routed_scaling_factor: float = 1.0,
        tie_word_embeddings: bool = False,
        use_cache: bool = False,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs: Any,
    ) -> None:
        if num_hidden_layers < 2:
            raise ValueError(f"num_hidden_layers must be >= 2, got {num_hidden_layers}")
        resolved_self_layers = num_hidden_layers // 2 if num_self_layers is None else int(num_self_layers)
        if not (0 < resolved_self_layers < num_hidden_layers):
            raise ValueError(
                f"num_self_layers must be in (0, {num_hidden_layers}), got {resolved_self_layers}"
            )
        resolved_cross_heads = (
            num_attention_heads if num_cross_attention_heads is None else int(num_cross_attention_heads)
        )
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})"
            )
        if resolved_cross_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_cross_attention_heads ({resolved_cross_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})"
            )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_self_layers = resolved_self_layers
        self.num_cross_layers = int(num_hidden_layers) - resolved_self_layers
        self.num_attention_heads = int(num_attention_heads)
        self.num_cross_attention_heads = resolved_cross_heads
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.sliding_window = int(sliding_window)
        self.qk_norm = bool(qk_norm)
        self.headwise_glu = bool(headwise_glu)
        self.hidden_act = str(hidden_act)
        self.attention_dropout = float(attention_dropout)
        self.swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else None
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)

        self.num_experts = int(num_experts) if num_experts else None
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.use_shared_expert_gate = bool(use_shared_expert_gate)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.router_norm_eps = float(router_norm_eps)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.use_cache = bool(use_cache)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None and self.num_experts > 0

    def is_self_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) < self.num_self_layers


class YOCORMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps)
        return normed.to(input_dtype) * self.weight


class YOCORotaryEmbedding(nn.Module):
    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        self.head_dim = int(config.head_dim)
        self.rope_theta = float(config.rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [..., num_heads, head_dim], cos/sin: [..., head_dim]
    cos_u = cos.unsqueeze(-2)
    sin_u = sin.unsqueeze(-2)
    q_embed = (q * cos_u) + (rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (rotate_half(k) * sin_u)
    return q_embed, k_embed


def _eager_varlen_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    window_left: int = -1,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Independent pure-PyTorch reference for causal / sliding-window varlen GQA.

    Shapes:
        q: [total_tokens, hq, head_dim]
        k: [total_tokens, hkv, head_dim]
        v: [total_tokens, hkv, v_dim]
        cu_seqlens: 1D int32 prefix sums [num_seqs + 1]
    """
    total_tokens, hq, head_dim = q.shape
    _, hkv, v_dim = v.shape
    groups = hq // hkv
    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)

    bounds = [int(v_i) for v_i in cu_seqlens.detach().cpu().tolist()]
    outputs: list[torch.Tensor] = []
    for seg_idx in range(len(bounds) - 1):
        start, end = bounds[seg_idx], bounds[seg_idx + 1]
        seg_len = end - start
        if seg_len == 0:
            outputs.append(q.new_zeros((0, hq, v_dim)))
            continue
        q_seg = q[start:end].float().transpose(0, 1)  # [hq, S, D]
        k_seg = k[start:end].float().transpose(0, 1)  # [hkv, S, D]
        v_seg = v[start:end].float().transpose(0, 1)  # [hkv, S, vd]
        if groups > 1:
            k_seg = k_seg.repeat_interleave(groups, dim=0)
            v_seg = v_seg.repeat_interleave(groups, dim=0)
        scores = torch.matmul(q_seg, k_seg.transpose(-1, -2)) * scale  # [hq, S, S]
        pos = torch.arange(seg_len, device=q.device)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # row_q - col_k
        valid = diff >= 0
        if window_left >= 0:
            valid = valid & (diff <= window_left)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_seg = torch.matmul(probs, v_seg).transpose(0, 1).to(q.dtype)  # [S, hq, vd]
        outputs.append(out_seg)
    if not outputs:
        return q.new_zeros((total_tokens, hq, v_dim))
    return torch.cat(outputs, dim=0)


class YOCOClampedMLP(nn.Module):
    def __init__(self, config: YOCOConfig, intermediate_size: int | None = None) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else int(intermediate_size)
        )
        self.hidden_act = config.hidden_act
        self.act_fn = ACT2FN[self.hidden_act]
        self.swiglu_limit = config.swiglu_limit
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.swiglu_limit is not None:
            gate = torch.clamp(gate, max=self.swiglu_limit)
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


class YOCOMoERouter(nn.Module):
    """L2 row-normalized top-k softmax router (`norm_linear` + `topk_routing`)."""

    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        if not config.num_experts:
            raise ValueError("YOCOMoERouter requires config.num_experts > 0")
        self.num_experts = int(config.num_experts)
        self.hidden_size = int(config.hidden_size)
        self.top_k = int(config.num_experts_per_tok)
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.norm_eps = float(config.router_norm_eps)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_float = self.weight.float()
        w_norm = w_float / w_float.norm(dim=1, keepdim=True).clamp(min=self.norm_eps)
        logits = F.linear(hidden_states.float(), w_norm)
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
        topk_vals, topk_idx = torch.topk(scores, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        routing_weights = topk_vals * self.routed_scaling_factor
        return routing_weights.to(hidden_states.dtype), topk_idx


class YOCOExperts(nn.Module):
    """Bank of routed clamped-SwiGLU experts."""

    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        if not config.num_experts:
            raise ValueError("YOCOExperts requires config.num_experts > 0")
        self.num_experts = int(config.num_experts)
        self.hidden_size = int(config.hidden_size)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.hidden_act = config.hidden_act
        self.act_fn = ACT2FN[self.hidden_act]
        self.swiglu_limit = config.swiglu_limit
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.moe_intermediate_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.moe_intermediate_size)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        weights = top_k_weights.reshape(-1, top_k_weights.shape[-1])

        out = torch.zeros_like(x)
        for expert_id in range(self.num_experts):
            token_idx, slot_idx = torch.where(idx == expert_id)
            if token_idx.numel() == 0:
                out = out + (
                    self.gate_up_proj[expert_id, :0].sum() + self.down_proj[expert_id, :0].sum()
                ).to(out.dtype)
                continue
            cur_x = x.index_select(0, token_idx)
            gate_up = F.linear(cur_x, self.gate_up_proj[expert_id])
            gate = gate_up[:, : self.moe_intermediate_size]
            up = gate_up[:, self.moe_intermediate_size :]
            if self.swiglu_limit is not None:
                gate = torch.clamp(gate, max=self.swiglu_limit)
                up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            activated = self.act_fn(gate) * up
            expert_out = F.linear(activated, self.down_proj[expert_id])
            weighted = expert_out * weights[token_idx, slot_idx].unsqueeze(-1).to(expert_out.dtype)
            out.index_add_(0, token_idx, weighted.to(out.dtype))
        return out.reshape(orig_shape)


class YOCOSparseMoeBlock(nn.Module):
    def __init__(self, config: YOCOConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.use_shared_expert_gate = config.use_shared_expert_gate

        self.gate = YOCOMoERouter(config)
        self.experts = YOCOExperts(config)
        self.shared_experts = YOCOClampedMLP(
            config, intermediate_size=config.shared_expert_intermediate_size
        )
        self.shared_expert_gate = (
            nn.Linear(self.hidden_size, 1, bias=False) if self.use_shared_expert_gate else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routing_weights, selected_experts = self.gate(hidden_states)
        routed_out = self.experts(hidden_states, selected_experts, routing_weights)
        shared_out = self.shared_experts(hidden_states)
        if self.shared_expert_gate is not None:
            shared_out = shared_out * torch.sigmoid(self.shared_expert_gate(hidden_states))
        return routed_out + shared_out


class YOCOSelfAttention(nn.Module):
    """Self-Decoder causal sliding-window grouped-query attention."""

    def __init__(self, config: YOCOConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.sliding_window = config.sliding_window
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.q_norm = (
            YOCORMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm = (
            YOCORMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.gate_proj = (
            nn.Linear(self.hidden_size, self.num_heads, bias=False)
            if config.headwise_glu
            else None
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        packed = hidden_states.reshape(-1, self.hidden_size)
        cos, sin = position_embeddings
        cos_packed = cos.reshape(-1, self.head_dim)
        sin_packed = sin.reshape(-1, self.head_dim)

        q = self.q_proj(packed).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(packed).reshape(-1, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(packed).reshape(-1, self.num_key_value_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos_packed, sin_packed)

        attn_output = _eager_varlen_gqa(
            q,
            k,
            v,
            cu_seqlens,
            window_left=self.sliding_window,
            softmax_scale=self.scaling,
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(packed)).unsqueeze(-1)
            attn_output = attn_output * gate
        attn_output = attn_output.reshape(-1, self.num_heads * self.head_dim)
        return self.o_proj(attn_output).reshape(orig_shape)


class YOCOCrossAttention(nn.Module):
    """Cross-Decoder query-only causal attention over the global shared KV cache."""

    def __init__(self, config: YOCOConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_cross_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.gate_proj = (
            nn.Linear(self.hidden_size, self.num_heads, bias=False)
            if config.headwise_glu
            else None
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        packed = hidden_states.reshape(-1, self.hidden_size)
        q = self.q_proj(packed).reshape(-1, self.num_heads, self.head_dim)
        k = key_states.reshape(-1, self.num_key_value_heads, self.head_dim)
        v = value_states.reshape(-1, self.num_key_value_heads, self.head_dim)

        attn_output = _eager_varlen_gqa(
            q,
            k,
            v,
            cu_seqlens,
            window_left=-1,
            softmax_scale=self.scaling,
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(packed)).unsqueeze(-1)
            attn_output = attn_output * gate
        attn_output = attn_output.reshape(-1, self.num_heads * self.head_dim)
        return self.o_proj(attn_output).reshape(orig_shape)


class YOCOSelfDecoderLayer(nn.Module):
    def __init__(self, config: YOCOConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = YOCOSelfAttention(config, layer_idx)
        self.post_attention_layernorm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            YOCOSparseMoeBlock(config) if config.is_moe else YOCOClampedMLP(config)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, position_embeddings, cu_seqlens)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


class YOCOCrossDecoderLayer(nn.Module):
    def __init__(self, config: YOCOConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cross_attn = YOCOCrossAttention(config, layer_idx)
        self.post_attention_layernorm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            YOCOSparseMoeBlock(config) if config.is_moe else YOCOClampedMLP(config)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = residual + self.cross_attn(
            hidden_states, key_states, value_states, cu_seqlens
        )

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


class YOCOPreTrainedModel(PreTrainedModel):
    config_class = YOCOConfig
    base_model_prefix = "model"

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, YOCORMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, YOCOMoERouter):
            module.weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, YOCOExperts):
            module.gate_up_proj.data.normal_(mean=0.0, std=std)
            module.down_proj.data.normal_(mean=0.0, std=std)


class YOCOModel(YOCOPreTrainedModel):
    def __init__(self, config: YOCOConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        layers: list[nn.Module] = []
        for idx in range(config.num_hidden_layers):
            if config.is_self_layer(idx):
                layers.append(YOCOSelfDecoderLayer(config, idx))
            else:
                layers.append(YOCOCrossDecoderLayer(config, idx))
        self.layers = nn.ModuleList(layers)
        self.kv_norm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cross_k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * config.head_dim, bias=False
        )
        self.cross_v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * config.head_dim, bias=False
        )
        self.norm = YOCORMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = YOCORotaryEmbedding(config)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        is_2d = input_ids.dim() == 2
        if is_2d:
            batch_size, seq_len = input_ids.shape
            flat_ids = input_ids.reshape(-1)
            if position_ids is None:
                position_ids = (
                    torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
                    .unsqueeze(0)
                    .expand(batch_size, seq_len)
                    .reshape(-1)
                )
            else:
                position_ids = position_ids.reshape(-1)
            if cu_seqlens is None:
                cu_seqlens = torch.arange(
                    0,
                    (batch_size + 1) * seq_len,
                    step=seq_len,
                    dtype=torch.int32,
                    device=input_ids.device,
                )
        else:
            flat_ids = input_ids
            total_tokens = flat_ids.shape[0]
            if position_ids is None:
                position_ids = torch.arange(total_tokens, dtype=torch.long, device=flat_ids.device)
            if cu_seqlens is None:
                cu_seqlens = torch.tensor(
                    [0, total_tokens], dtype=torch.int32, device=flat_ids.device
                )

        hidden_states = self.embed_tokens(flat_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for idx in range(self.config.num_self_layers):
            hidden_states = self.layers[idx](hidden_states, position_embeddings, cu_seqlens)

        kv_hidden = self.kv_norm(hidden_states)
        key_states = self.cross_k_proj(kv_hidden).reshape(
            -1, self.config.num_key_value_heads, self.config.head_dim
        )
        value_states = self.cross_v_proj(kv_hidden).reshape(
            -1, self.config.num_key_value_heads, self.config.head_dim
        )

        for idx in range(self.config.num_self_layers, self.config.num_hidden_layers):
            hidden_states = self.layers[idx](hidden_states, key_states, value_states, cu_seqlens)

        hidden_states = self.norm(hidden_states)
        if is_2d:
            hidden_states = hidden_states.reshape(
                input_ids.shape[0], input_ids.shape[1], self.config.hidden_size
            )
        return SimpleNamespace(last_hidden_state=hidden_states)


class YOCOForCausalLM(YOCOPreTrainedModel):
    def __init__(self, config: YOCOConfig) -> None:
        super().__init__(config)
        self.model = YOCOModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            if logits.dim() == 3:
                shift_logits = logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size)
                shift_labels = labels[:, 1:].contiguous().view(-1)
            else:
                shift_logits = logits
                shift_labels = labels.view(-1)
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            last_hidden_state=outputs.last_hidden_state,
        )
