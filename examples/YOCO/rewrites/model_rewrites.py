"""Surgical in-memory rewrites wiring YOCO onto nnScaler's ring/zigzag CP and MoE ops."""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType, SimpleNamespace
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from nnscaler.customized_ops.ring_attention.maybe_shuffle import (
    wrap_maybe_shuffle,
    wrap_maybe_unshuffle,
)
from nnscaler.customized_ops.ring_attention.sliding_window_attn import (
    wrap_sliding_window_attn_func,
)
from nnscaler.customized_ops.ring_attention.zigzag_allgather_attn_varlen import (
    wrap_zigzag_allgather_attn_varlen_func,
)

from examples.YOCO.modeling_yoco import (
    YOCOCrossAttention,
    YOCOForCausalLM,
    YOCOModel,
    YOCOSelfAttention,
    YOCOSparseMoeBlock,
    apply_rotary_pos_emb,
)
from examples.YOCO.ops.moe_ops import (
    yoco_moe_expanded_down,
    yoco_moe_expanded_gate_up,
    yoco_moe_grouped_gemm,
    yoco_moe_route,
)


@dataclass
class RewriteConfig:
    use_context_parallel: bool = True
    cp_size: int | None = None
    expand_moe_ops: bool = False
    sum_ce_loss: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_context_parallel": self.use_context_parallel,
            "cp_size": self.cp_size,
            "expand_moe_ops": self.expand_moe_ops,
            "sum_ce_loss": self.sum_ce_loss,
        }


def _make_self_attn_forward(cp_size: int | None):
    def _rewritten_self_attn_forward(
        self: YOCOSelfAttention,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        is_packed_2d = hidden_states.dim() == 2
        packed = (
            hidden_states
            if is_packed_2d
            else hidden_states.reshape(-1, self.hidden_size)
        )
        cos, sin = position_embeddings
        cos_packed = cos if cos.dim() == 2 else cos.reshape(-1, self.head_dim)
        sin_packed = sin if sin.dim() == 2 else sin.reshape(-1, self.head_dim)

        q = self.q_proj(packed).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(packed).reshape(-1, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(packed).reshape(-1, self.num_key_value_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos_packed, sin_packed)

        dropout_p = 0.0
        if self.training:
            dropout_p = float(self.attention_dropout)
        attn_output = wrap_sliding_window_attn_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            None,
            dropout_p=dropout_p,
            softmax_scale=self.scaling,
            causal=True,
            window_size=(self.sliding_window, 0),
            cp_size=cp_size,
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(packed)).unsqueeze(-1)
            attn_output = attn_output * gate
        attn_output = attn_output.reshape(-1, self.num_heads * self.head_dim)
        out = self.o_proj(attn_output)
        return out if is_packed_2d else out.reshape(hidden_states.shape)

    return _rewritten_self_attn_forward


def _make_cross_attn_forward(cp_size: int | None):
    def _rewritten_cross_attn_forward(
        self: YOCOCrossAttention,
        hidden_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        is_packed_2d = hidden_states.dim() == 2
        packed = (
            hidden_states
            if is_packed_2d
            else hidden_states.reshape(-1, self.hidden_size)
        )
        q = self.q_proj(packed).reshape(-1, self.num_heads, self.head_dim)
        k = key_states if key_states.dim() == 3 else key_states.reshape(-1, self.num_key_value_heads, self.head_dim)
        v = value_states if value_states.dim() == 3 else value_states.reshape(-1, self.num_key_value_heads, self.head_dim)

        dropout_p = 0.0
        if self.training:
            dropout_p = float(self.attention_dropout)
        attn_output = wrap_zigzag_allgather_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            None,
            dropout_p=dropout_p,
            softmax_scale=self.scaling,
            causal=True,
            window_size=(-1, -1),
            cp_size=cp_size,
            cp_sharded_kv=True,
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(packed)).unsqueeze(-1)
            attn_output = attn_output * gate
        attn_output = attn_output.reshape(-1, self.num_heads * self.head_dim)
        out = self.o_proj(attn_output)
        return out if is_packed_2d else out.reshape(hidden_states.shape)

    return _rewritten_cross_attn_forward


def _make_yoco_model_forward(use_context_parallel: bool, cp_size: int | None):
    def _rewritten_model_forward(
        self: YOCOModel,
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

        # Compute shared global KV cache ONCE in sequential row order before zigzag shuffle
        kv_hidden = self.kv_norm(hidden_states)
        key_states = self.cross_k_proj(kv_hidden).reshape(
            -1, self.config.num_key_value_heads, self.config.head_dim
        )
        value_states = self.cross_v_proj(kv_hidden).reshape(
            -1, self.config.num_key_value_heads, self.config.head_dim
        )

        if use_context_parallel:
            hidden_states = wrap_maybe_shuffle(hidden_states, cu_seqlens, cp_size=cp_size)

        for idx in range(self.config.num_self_layers, self.config.num_hidden_layers):
            hidden_states = self.layers[idx](hidden_states, key_states, value_states, cu_seqlens)

        if use_context_parallel:
            hidden_states = wrap_maybe_unshuffle(hidden_states, cu_seqlens, cp_size=cp_size)

        hidden_states = self.norm(hidden_states)
        if is_2d:
            hidden_states = hidden_states.reshape(
                batch_size, seq_len, self.config.hidden_size
            )
        return SimpleNamespace(last_hidden_state=hidden_states)

    return _rewritten_model_forward


def _rewritten_moe_fused_forward(
    self: YOCOSparseMoeBlock,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    routing_weights, selected_experts = yoco_moe_route(
        hidden_states,
        self.gate.weight,
        top_k=self.top_k,
        norm_eps=self.gate.norm_eps,
        routed_scaling_factor=self.gate.routed_scaling_factor,
        norm_topk_prob=self.gate.norm_topk_prob,
    )
    routed_out = yoco_moe_grouped_gemm(
        hidden_states,
        routing_weights,
        selected_experts,
        self.experts.gate_up_proj,
        self.experts.down_proj,
        local_expert_start=0,
        local_expert_end=None,
        swiglu_limit=self.experts.swiglu_limit,
        hidden_act=self.experts.hidden_act,
    )
    shared_out = self.shared_experts(hidden_states)
    if self.shared_expert_gate is not None:
        shared_out = shared_out * torch.sigmoid(self.shared_expert_gate(hidden_states))
    return routed_out + shared_out


def _split_expert_gate_up_inplace(moe_block: YOCOSparseMoeBlock) -> None:
    experts = moe_block.experts
    if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj"):
        return
    inter = experts.moe_intermediate_size
    gu = experts.gate_up_proj
    if gu.is_meta:
        gate_w = nn.Parameter(
            torch.empty(
                (experts.num_experts, inter, experts.hidden_size),
                dtype=gu.dtype,
                device=gu.device,
            ),
            requires_grad=gu.requires_grad,
        )
        up_w = nn.Parameter(
            torch.empty(
                (experts.num_experts, inter, experts.hidden_size),
                dtype=gu.dtype,
                device=gu.device,
            ),
            requires_grad=gu.requires_grad,
        )
    else:
        with torch.no_grad():
            gate_w = nn.Parameter(gu[:, :inter, :].contiguous(), requires_grad=gu.requires_grad)
            up_w = nn.Parameter(gu[:, inter:, :].contiguous(), requires_grad=gu.requires_grad)
    del experts._parameters["gate_up_proj"]
    experts.register_parameter("gate_proj", gate_w)
    experts.register_parameter("up_proj", up_w)


def _rewritten_moe_expanded_forward(
    self: YOCOSparseMoeBlock,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    routing_weights, selected_experts = yoco_moe_route(
        hidden_states,
        self.gate.weight,
        top_k=self.top_k,
        norm_eps=self.gate.norm_eps,
        routed_scaling_factor=self.gate.routed_scaling_factor,
        norm_topk_prob=self.gate.norm_topk_prob,
    )
    activated = yoco_moe_expanded_gate_up(
        hidden_states,
        selected_experts,
        self.experts.gate_proj,
        self.experts.up_proj,
        swiglu_limit=self.experts.swiglu_limit,
        hidden_act=self.experts.hidden_act,
    )
    routed_out = yoco_moe_expanded_down(
        activated,
        routing_weights,
        selected_experts,
        self.experts.down_proj,
    )
    shared_out = self.shared_experts(hidden_states)
    if self.shared_expert_gate is not None:
        shared_out = shared_out * torch.sigmoid(self.shared_expert_gate(hidden_states))
    return routed_out + shared_out


def apply_yoco_rewrites(
    model: YOCOForCausalLM,
    cfg: RewriteConfig | None = None,
) -> dict[str, Any]:
    """Patch a live `YOCOForCausalLM` instance in-memory for nnScaler compilation."""
    cfg = cfg or RewriteConfig()
    summary = {
        "self_attn_patched": 0,
        "cross_attn_patched": 0,
        "moe_blocks_patched": 0,
        "moe_mode": "expanded" if cfg.expand_moe_ops else "fused",
        "use_context_parallel": cfg.use_context_parallel,
        "cp_size": cfg.cp_size,
    }

    self_attn_fn = _make_self_attn_forward(cfg.cp_size)
    cross_attn_fn = _make_cross_attn_forward(cfg.cp_size)

    for module in model.modules():
        if isinstance(module, YOCOSelfAttention):
            module.forward = MethodType(self_attn_fn, module)
            summary["self_attn_patched"] += 1
        elif isinstance(module, YOCOCrossAttention):
            module.forward = MethodType(cross_attn_fn, module)
            summary["cross_attn_patched"] += 1
        elif isinstance(module, YOCOSparseMoeBlock):
            if cfg.expand_moe_ops:
                _split_expert_gate_up_inplace(module)
                module.forward = MethodType(_rewritten_moe_expanded_forward, module)
            else:
                module.forward = MethodType(_rewritten_moe_fused_forward, module)
            summary["moe_blocks_patched"] += 1

    model.model.forward = MethodType(
        _make_yoco_model_forward(cfg.use_context_parallel, cfg.cp_size),
        model.model,
    )
    return summary


class YOCOCausalLMTaskWrapper(nn.Module):
    """End-to-end training wrapper unpacking `samples` and computing token-normalized CE loss."""

    def __init__(self, model: YOCOForCausalLM, *, sum_ce_loss: bool = True) -> None:
        super().__init__()
        self.model = model
        self.sum_ce_loss = bool(sum_ce_loss)

    def forward(self, samples: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = samples["input_ids"]
        position_ids = samples["position_ids"] if "position_ids" in samples else None
        cu_seqlens = samples["cu_seqlens"] if "cu_seqlens" in samples else None
        labels = samples["labels"]

        if not self.sum_ce_loss:
            out = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                cu_seqlens=cu_seqlens,
                labels=labels,
            )
            return out.loss

        outputs = self.model.model(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )
        logits = self.model.lm_head(outputs.last_hidden_state)
        if logits.dim() == 3:
            shift_logits = logits[:, :-1, :].contiguous().view(-1, self.model.config.vocab_size)
            shift_labels = labels[:, 1:].contiguous().view(-1)
        else:
            shift_logits = logits
            shift_labels = labels
        loss_sum = F.cross_entropy(
            shift_logits.float(),
            shift_labels,
            reduction="sum",
            ignore_index=-100,
        )
        if "valid_token_count" in samples:
            denom = samples["valid_token_count"].sum().clamp(min=1.0).to(loss_sum.dtype)
        else:
            denom = (shift_labels != -100).sum().float().clamp(min=1.0).to(loss_sum.dtype)
        return loss_sum / denom


YOCOCompileWrapper = YOCOCausalLMTaskWrapper
