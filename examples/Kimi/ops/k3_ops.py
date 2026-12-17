# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom nnScaler operators for Kimi-K3 (2.8T-A104B) and Kimi-K3.1-Pro (DSA).

Registers static-boundary `IRDimops` with differentiable PyTorch CPU/CUDA
implementations and exact `fake_fn` metadata for:
  1. `kimi_k3_short_conv1d`: head-partitionable depthwise causal Conv1d on `[B, S, H, D]`
     with `[H*D, 1, K]` `ShortConvolution` weight (`b s^ h d^, (h d^) 1^ k^ -> b s^ h d^`).
  2. `kimi_k3_forget_gate`: head-partitionable KDA forget gate supporting both
     `safe_gate` (`lower_bound * sigmoid(exp(A_log) * (f + dt_bias))`) and
     unbounded `-exp(A_log) * softplus(f + dt_bias)` (`b s h d^, (h d^), h -> b s h d^`).
  3. `kimi_k3_attn_res`: cross-layer Block Attention Residual (`_apply_attn_res`)
     over `prefix_sum` and `block_residual` (`b s d^, b s k^ d^, d^, 1^ d^ -> b s d^`).
  4. `kimi_k3_causal_mask` & `kimi_k31_dsa_mask`: non-differentiable `[B, 1, S, S]`
     additive causal / Kimi-K3.1-Pro DSA Lightning Indexer top-k sparse attention masks.
  5. `kimi_k3_vision_pos_emb`, `kimi_k3_vision_rope_and_cu`, and `kimi_k3_tpool_patch_merger`:
     MoonViT-V2 dynamic `grid_thws` 3D positional interpolation, 2D RoPE + `cu_seqlens`,
     and `sd2_tpool` spatial-temporal patch merger without `.tolist()` FX graph breaks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from nnscaler.graph.parser.register import CustomizedOps, register_op
from nnscaler.ir.cten import IRObject


def _unwrap_int(val: Any) -> int:
    return int(val.value) if isinstance(val, IRObject) else int(val)


# ============================================================================
# 1. Head-Partitionable ShortConvolution (`kimi_k3_short_conv1d`)
# ============================================================================

def kimi_k3_short_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    """Depthwise causal conv1d on `[B, S, H, D]` with `[H * D, 1, K]` weight."""
    bsz, seq_len, num_heads, head_dim = x.shape
    channels = num_heads * head_dim
    kernel_size = weight.shape[-1]
    x_bcs = x.reshape(bsz, seq_len, channels).transpose(1, 2)
    y = F.conv1d(x_bcs, weight, bias=None, stride=1, padding=kernel_size - 1, groups=channels)
    y = y[..., :seq_len]
    if activation in ("silu", "swish"):
        y = F.silu(y)
    elif activation not in (None, "identity", "none"):
        from transformers.activations import ACT2FN
        y = ACT2FN[activation](y)
    return y.transpose(1, 2).reshape(bsz, seq_len, num_heads, head_dim)


def kimi_k3_short_conv1d_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    return torch.empty_like(
        x,
        requires_grad=torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad),
    )


def kimi_k3_short_conv1d_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 2:
        raise ValueError(f"kimi_k3_short_conv1d expects 2 tensor inputs, got {len(args)}")
    d = int(args[0].shape[-1])
    return f"b s^ h {d}^, (h {d}^) 1^ k^ -> b s^ h {d}^"


# ============================================================================
# 2. Head-Partitionable KDA Forget Gate (`kimi_k3_forget_gate`)
# ============================================================================

def kimi_k3_forget_gate(
    f_out: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    lower_bound: float | None = -5.0,
) -> torch.Tensor:
    """Kimi-K3 KDA forget gate (`safe_gate` lower-bounded sigmoid or softplus)."""
    bsz, seq_len, num_heads, head_dim = f_out.shape
    g_pre = f_out.float() + dt_bias.float().view(1, 1, num_heads, head_dim)
    decay = torch.exp(A_log.float().view(1, 1, num_heads, 1))
    if lower_bound is not None:
        return float(lower_bound) * torch.sigmoid(decay * g_pre)
    sp = torch.where(g_pre > 20.0, g_pre, F.softplus(g_pre))
    return -decay * sp


def kimi_k3_forget_gate_fake(
    f_out: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    lower_bound: float | None = -5.0,
) -> torch.Tensor:
    return torch.empty(
        f_out.shape,
        dtype=torch.float32,
        device=f_out.device,
        requires_grad=torch.is_grad_enabled() and any(
            t.requires_grad for t in (f_out, dt_bias, A_log)
        ),
    )


def kimi_k3_forget_gate_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 3:
        raise ValueError(f"kimi_k3_forget_gate expects 3 tensor inputs, got {len(args)}")
    d = int(args[0].shape[-1])
    return f"b s h {d}^, (h {d}^), h -> b s h {d}^"


# ============================================================================
# 3. Cross-Layer Block Attention Residual (`kimi_k3_attn_res`)
# ============================================================================

def kimi_k3_attn_res(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact `_apply_attn_res` from Kimi-K3 (`modeling_kimi_linear.py:846-880`)."""
    v = torch.cat([block_residual, prefix_sum.unsqueeze(2)], dim=2)
    v_float = v.float()
    k = v_float * torch.rsqrt(v_float.pow(2).mean(-1, keepdim=True) + eps)
    score_weight = norm_weight.float() * proj_weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = torch.softmax(scores, dim=-1).unsqueeze(-2)
    out = torch.matmul(probs, v_float).squeeze(-2)
    return out.to(prefix_sum.dtype)


def kimi_k3_attn_res_fake(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.empty_like(
        prefix_sum,
        requires_grad=torch.is_grad_enabled() and any(
            t.requires_grad for t in (prefix_sum, block_residual, norm_weight, proj_weight)
        ),
    )


def kimi_k3_attn_res_anno(*args: Any, **kwargs: Any) -> str:
    if len(args) < 4:
        raise ValueError(f"kimi_k3_attn_res expects 4 tensor inputs, got {len(args)}")
    return "b s d^, b s k^ d^, d^, 1^ d^ -> b s d^"


# ============================================================================
# 4. Causal & Kimi-K3.1-Pro DSA Top-K Sparse Masks (`requires_grad=False`)
# ============================================================================

@torch.no_grad()
def kimi_k3_causal_mask(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Build local 4D `[B, 1, S, S]` causal + key-padding additive mask."""
    bsz, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    min_val = torch.finfo(dtype).min
    idx = torch.arange(seq_len, device=hidden_states.device)
    causal_allow = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [S, S]
    key_allow = attention_mask.to(torch.bool).unsqueeze(1)  # [B, 1, S]
    allow = causal_allow.unsqueeze(0) & key_allow
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=hidden_states.device)
    return mask.masked_fill(~allow.unsqueeze(1), min_val)


def kimi_k3_causal_mask_fake(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape
    return torch.zeros(
        (bsz, 1, seq_len, seq_len),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        requires_grad=False,
    )


def kimi_k3_causal_mask_anno(*args: Any, **kwargs: Any) -> str:
    return "b s^ h^, b s^ -> b 1^ s^ s^"


@torch.no_grad()
def kimi_k31_dsa_mask(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    attention_mask: torch.Tensor,
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    weights_proj: torch.Tensor,
    index_num_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 2048,
    index_skip_topk_offset: int = 1,
    ln_eps: float = 1e-5,
) -> torch.Tensor:
    """Kimi-K3.1-Pro NoPE DSA Lightning Indexer causal top-k additive mask `[B, 1, S, S]`."""
    bsz, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    min_val = torch.finfo(dtype).min
    causal_4d = kimi_k3_causal_mask(hidden_states, attention_mask)
    if seq_len <= index_topk:
        return causal_4d

    q_idx = F.linear(q_c.float(), wq_b.float()).view(bsz, seq_len, index_num_heads, index_head_dim)
    k_idx = F.layer_norm(
        F.linear(hidden_states.float(), wk.float()),
        (index_head_dim,),
        k_norm_w.float(),
        k_norm_b.float(),
        ln_eps,
    )
    w_idx = F.linear(hidden_states.float(), weights_proj.float()) * (index_num_heads ** -0.5)
    raw = torch.einsum("bshd,btd->bsht", q_idx, k_idx)
    scores = (F.relu(raw) * w_idx.unsqueeze(-1) * (index_head_dim ** -0.5)).sum(dim=2)  # [B, S, S]

    idx = torch.arange(seq_len, device=hidden_states.device)
    causal_allow = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0) & attention_mask.to(torch.bool).unsqueeze(1)
    scores = scores.masked_fill(~causal_allow, float("-inf"))

    if index_skip_topk_offset > 0:
        local_band = (idx.unsqueeze(1) - idx.unsqueeze(0) < index_skip_topk_offset) & (
            idx.unsqueeze(0) <= idx.unsqueeze(1)
        )
        scores = torch.where(local_band.unsqueeze(0), torch.full_like(scores, 1e9), scores)

    k_sel = min(int(index_topk), seq_len)
    topk_idx = torch.topk(scores, k=k_sel, dim=-1, sorted=False).indices
    sparse_mask = torch.full((bsz, seq_len, seq_len), min_val, dtype=dtype, device=hidden_states.device)
    sparse_mask.scatter_(-1, topk_idx, 0.0)
    sparse_mask = sparse_mask.masked_fill(~causal_allow, min_val)
    return sparse_mask.unsqueeze(1)


def kimi_k31_dsa_mask_fake(
    hidden_states: torch.Tensor,
    q_c: torch.Tensor,
    attention_mask: torch.Tensor,
    wq_b: torch.Tensor,
    wk: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    weights_proj: torch.Tensor,
    index_num_heads: int = 32,
    index_head_dim: int = 128,
    index_topk: int = 2048,
    index_skip_topk_offset: int = 1,
    ln_eps: float = 1e-5,
) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape
    return torch.zeros(
        (bsz, 1, seq_len, seq_len),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
        requires_grad=False,
    )


def kimi_k31_dsa_mask_anno(*args: Any, **kwargs: Any) -> str:
    return "b s^ h^, b s^ ql^, b s^, qd^ ql^, dh^ h^, dh^, dh^, nh^ h^ -> b 1^ s^ s^"


# ============================================================================
# 5. MoonViT-V2 Vision Custom Operators
# ============================================================================

def kimi_k3_vision_pos_emb(
    x: torch.Tensor,
    grid_thws: torch.Tensor,
    pos_weight: torch.Tensor,
    time_weight: torch.Tensor,
    interpolation_mode: str = "bicubic",
) -> torch.Tensor:
    """Exact `Learnable2DInterpPosEmbDivided_fixed` without `.tolist()` FX graph break."""
    pos_embs = []
    h0, w0, dim = pos_weight.shape
    t0 = time_weight.shape[0]
    for t, h, w in grid_thws.tolist():
        if (h, w) == (h0, w0):
            pos_emb_2d = pos_weight.flatten(0, 1)
        else:
            pos_emb_2d = (
                F.interpolate(
                    pos_weight.permute(2, 0, 1).unsqueeze(0).float(),
                    size=(h, w),
                    mode=interpolation_mode,
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 2, 0)
                .reshape(-1, dim)
                .to(pos_weight.dtype)
            )
        if t == 1:
            pos_emb_3d = pos_emb_2d
        else:
            pos_emb_t = F.interpolate(
                time_weight.permute(1, 2, 0).float(),
                size=(t,),
                mode="linear",
                align_corners=False,
            ).transpose(0, 2).reshape(t, dim).to(time_weight.dtype)
            pos_emb_3d = (pos_emb_2d.unsqueeze(0) + pos_emb_t.unsqueeze(1)).reshape(-1, dim)
        pos_embs.append(pos_emb_3d)
    anchor = (pos_weight[:0].sum() + time_weight[:0].sum()).to(x.dtype)
    return x + anchor + torch.cat(pos_embs, dim=0).to(x.dtype)


def kimi_k3_vision_pos_emb_fake(
    x: torch.Tensor,
    grid_thws: torch.Tensor,
    pos_weight: torch.Tensor,
    time_weight: torch.Tensor,
    interpolation_mode: str = "bicubic",
) -> torch.Tensor:
    return torch.empty_like(
        x,
        requires_grad=torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, pos_weight, time_weight)
        ),
    )


def kimi_k3_vision_pos_emb_anno(*args: Any, **kwargs: Any) -> str:
    return "s^ d^, g^ 3^, h0^ w0^ d^, t0^ 1^ d^ -> s^ d^"


@torch.no_grad()
def kimi_k3_vision_rope_and_cu(
    hidden_states: torch.Tensor,
    grid_thws: torch.Tensor,
    head_dim: int = 128,
    max_height: int = 512,
    max_width: int = 512,
    theta_base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Real-valued `(cos, sin)` (`[S, head_dim // 2]`) + `cu_seqlens` (`[G + 1]` int32) for MoonViT-V2."""
    dev = hidden_states.device
    freqs = 1.0 / (theta_base ** (torch.arange(0, head_dim, 4, device=dev, dtype=torch.float32)[: (head_dim // 4)] / head_dim))
    n = max_height * max_width
    flat_pos = torch.arange(0, n, device=dev, dtype=torch.float32)
    x_pos = flat_pos % max_width
    y_pos = flat_pos // max_width
    x_freqs = torch.outer(x_pos, freqs)
    y_freqs = torch.outer(y_pos, freqs)
    angles_grid = torch.cat([x_freqs.unsqueeze(-1), y_freqs.unsqueeze(-1)], dim=-1).reshape(
        max_height, max_width, head_dim // 2
    )
    angles_list = []
    for t, h, w in grid_thws.tolist():
        angles_list.append(angles_grid[:h, :w].reshape(1, h * w, head_dim // 2).expand(t, -1, -1).reshape(-1, head_dim // 2))
    angles = torch.cat(angles_list, dim=0)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    lengths = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=dev),
            (grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2]).to(torch.int32),
        ],
        dim=0,
    )
    cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
    return cos, sin, cu_seqlens


def kimi_k3_vision_rope_and_cu_fake(
    hidden_states: torch.Tensor,
    grid_thws: torch.Tensor,
    head_dim: int = 128,
    max_height: int = 512,
    max_width: int = 512,
    theta_base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s = hidden_states.shape[0]
    g = grid_thws.shape[0]
    dev = hidden_states.device
    half_d = head_dim // 2
    if hidden_states.is_meta:
        cu = torch.empty((g + 1,), dtype=torch.int32, device=dev)
    else:
        step = max(1, s // max(1, g))
        cu = torch.arange(0, g + 1, dtype=torch.int32, device=dev) * step
        cu[-1] = s
    return (
        torch.ones((s, half_d), dtype=torch.float32, device=dev, requires_grad=False),
        torch.zeros((s, half_d), dtype=torch.float32, device=dev, requires_grad=False),
        cu,
    )


def kimi_k3_vision_rope_and_cu_anno(*args: Any, **kwargs: Any) -> str:
    s = int(args[0].shape[0])
    g_plus_1 = int(args[1].shape[0]) + 1
    head_dim = _unwrap_int(args[2] if len(args) >= 3 else kwargs.get("head_dim", 128))
    return f"{s}^ d^, g^ 3^ -> {s}^ {head_dim // 2}^, {s}^ {head_dim // 2}^, {g_plus_1}^"


def kimi_k3_tpool_patch_merger(
    x: torch.Tensor,
    grid_thws: torch.Tensor,
    merge_h: int = 2,
    merge_w: int = 2,
    num_merged_tokens: int = -1,
) -> torch.Tensor:
    """Exact `tpool_patch_merger` returning concatenated `[N_merged, merge_h * merge_w * D]`."""
    d_model = x.shape[-1]
    outputs = []
    pre_sum = 0
    for t, h, w in grid_thws.tolist():
        seq = x[pre_sum : pre_sum + t * h * w]
        nh, nw = h // merge_h, w // merge_w
        reshaped = seq.view(t, nh, merge_h, nw, merge_w, d_model)
        pooled = reshaped.permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
        outputs.append(pooled.view(nh * nw, merge_h * merge_w * d_model))
        pre_sum += t * h * w
    return torch.cat(outputs, dim=0)


def kimi_k3_tpool_patch_merger_fake(
    x: torch.Tensor,
    grid_thws: torch.Tensor,
    merge_h: int = 2,
    merge_w: int = 2,
    num_merged_tokens: int = -1,
) -> torch.Tensor:
    d_model = x.shape[-1]
    if num_merged_tokens > 0:
        n_out = int(num_merged_tokens)
    elif not grid_thws.is_meta:
        n_out = sum(
            (int(h) // merge_h) * (int(w) // merge_w)
            for _, h, w in grid_thws.detach().cpu().tolist()
        )
    else:
        n_out = x.shape[0] // (merge_h * merge_w)
    return x.new_empty(
        (n_out, merge_h * merge_w * d_model),
        requires_grad=torch.is_grad_enabled() and x.requires_grad,
    )


def kimi_k3_tpool_patch_merger_anno(*args: Any, **kwargs: Any) -> str:
    s = int(args[0].shape[0])
    d = int(args[0].shape[-1])
    mh = _unwrap_int(args[2] if len(args) >= 3 else kwargs.get("merge_h", 2))
    mw = _unwrap_int(args[3] if len(args) >= 4 else kwargs.get("merge_w", 2))
    n_merged = _unwrap_int(args[4] if len(args) >= 5 else kwargs.get("num_merged_tokens", -1))
    if n_merged <= 0:
        n_merged = s // (mh * mw)
    return f"{s}^ {d}^, g^ 3^ -> {n_merged}^ {mh * mw * d}^"


def register_k3_ops() -> dict[str, str]:
    """Idempotently register all Kimi-K3 / Kimi-K3.1-Pro custom operators."""
    status: dict[str, str] = {}
    specs = (
        (kimi_k3_short_conv1d, kimi_k3_short_conv1d_anno, kimi_k3_short_conv1d_fake),
        (kimi_k3_forget_gate, kimi_k3_forget_gate_anno, kimi_k3_forget_gate_fake),
        (kimi_k3_attn_res, kimi_k3_attn_res_anno, kimi_k3_attn_res_fake),
        (kimi_k3_causal_mask, kimi_k3_causal_mask_anno, kimi_k3_causal_mask_fake),
        (kimi_k31_dsa_mask, kimi_k31_dsa_mask_anno, kimi_k31_dsa_mask_fake),
        (kimi_k3_vision_pos_emb, kimi_k3_vision_pos_emb_anno, kimi_k3_vision_pos_emb_fake),
        (kimi_k3_vision_rope_and_cu, kimi_k3_vision_rope_and_cu_anno, kimi_k3_vision_rope_and_cu_fake),
        (kimi_k3_tpool_patch_merger, kimi_k3_tpool_patch_merger_anno, kimi_k3_tpool_patch_merger_fake),
    )
    for fn, anno, fake_fn in specs:
        sig = f"{fn.__module__}.{fn.__qualname__}"
        if sig in CustomizedOps.kOpMap:
            status[sig] = "already_registered"
            continue
        register_op(anno, fake_fn=fake_fn)(fn)
        status[sig] = "registered"
    return status
