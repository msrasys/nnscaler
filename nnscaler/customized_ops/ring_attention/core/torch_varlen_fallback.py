#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Pure-PyTorch differentiable fallback for FlashAttention (varlen & 4D).

Used when the ``flash_attn`` CUDA extension is unavailable or when input tensors
reside on CPU (for example during 0-GPU golden parity checks, compiled CPU
training verification, or CPU distributed tests). Matches FlashAttention's
bottom-right causal/sliding-window alignment, GQA head broadcasting, LSE layout,
and zero-query-length segment handling required by zigzag ring attention.
"""

from typing import Optional, Tuple
import torch
from torch import Tensor


def _normalize_window(
    causal: bool,
    window_left: int,
    window_right: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> Tuple[bool, int, int]:
    """Match ``flash_api.cpp`` window normalization rules."""
    wl = int(window_left)
    wr = int(window_right)
    if wl >= max_seqlen_k:
        wl = -1
    if wr >= max_seqlen_k:
        wr = -1
    if max_seqlen_q == 1 and not (wl >= 0 or wr >= 0):
        causal = False
    if causal:
        wr = 0
    return bool(causal), wl, wr


def _build_keep_mask(
    sq: int,
    sk: int,
    causal: bool,
    wl: int,
    wr: int,
    device: torch.device,
) -> Tensor:
    rows = torch.arange(sq, device=device).unsqueeze(1)
    cols = torch.arange(sk, device=device).unsqueeze(0)
    offset = sk - sq
    keep = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if causal or wr >= 0:
        right = 0 if causal else wr
        keep = keep & (cols <= rows + offset + right)
    if wl >= 0:
        keep = keep & (cols >= rows + offset - wl)
    return keep


def _expand_kv_heads(t: Tensor, q_heads: int) -> Tensor:
    kv_heads = t.shape[1]
    if q_heads == kv_heads:
        return t
    if q_heads % kv_heads != 0:
        raise ValueError(
            f"Query heads ({q_heads}) must be divisible by KV heads ({kv_heads})."
        )
    group = q_heads // kv_heads
    return t.unsqueeze(2).expand(t.shape[0], kv_heads, group, t.shape[2]).reshape(
        t.shape[0], q_heads, t.shape[2]
    )


def _reduce_kv_grad(grad_expanded: Tensor, kv_heads: int) -> Tensor:
    q_heads = grad_expanded.shape[1]
    if q_heads == kv_heads:
        return grad_expanded
    group = q_heads // kv_heads
    return grad_expanded.view(
        grad_expanded.shape[0], kv_heads, group, grad_expanded.shape[2]
    ).sum(dim=2)


def _segment_alibi_bias(
    alibi_slopes: Optional[Tensor],
    seg_idx: int,
    q_heads: int,
    sq: int,
    sk: int,
    device: torch.device,
) -> Optional[Tensor]:
    if alibi_slopes is None:
        return None
    slopes = alibi_slopes[seg_idx] if alibi_slopes.dim() == 2 else alibi_slopes
    slopes = slopes.to(device=device, dtype=torch.float32).view(q_heads, 1, 1)
    rows = torch.arange(sq, device=device, dtype=torch.float32).view(1, sq, 1)
    cols = torch.arange(sk, device=device, dtype=torch.float32).view(1, 1, sk)
    offset = sk - sq
    # Match FlashAttention bottom-right relative position bias: col - (row + offset)
    return slopes * (cols - (rows + offset))


def torch_flash_attn_varlen_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    return_softmax: bool = False,
    block_table: Optional[Tensor] = None,
    leftpad_k: Optional[Tensor] = None,
    seqused_k: Optional[Tensor] = None,
    zero_tensors: bool = False,
    window_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
    """Pure-PyTorch equivalent of ``_flash_attn_varlen_forward``."""
    if block_table is not None or leftpad_k is not None or seqused_k is not None:
        raise NotImplementedError(
            "Paged/leftpad/seqused KV is not supported in CPU varlen fallback."
        )
    if window_size is not None:
        window_size_left, window_size_right = window_size

    total_q, q_heads, head_dim = q.shape
    v_dim = v.shape[2]
    scale = (head_dim ** -0.5) if softmax_scale is None else float(softmax_scale)
    causal, wl, wr = _normalize_window(
        causal,
        window_size_left,
        window_size_right,
        int(max_seqlen_q),
        int(max_seqlen_k),
    )

    out = torch.zeros((total_q, q_heads, v_dim), dtype=q.dtype, device=q.device)
    lse = torch.full((q_heads, total_q), float("inf"), dtype=torch.float32, device=q.device)

    num_seqs = cu_seqlens_q.numel() - 1
    q_bounds = cu_seqlens_q.tolist()
    k_bounds = cu_seqlens_k.tolist()

    for b_idx in range(num_seqs):
        q_start, q_end = int(q_bounds[b_idx]), int(q_bounds[b_idx + 1])
        k_start, k_end = int(k_bounds[b_idx]), int(k_bounds[b_idx + 1])
        sq = q_end - q_start
        sk = k_end - k_start
        if sq == 0:
            continue
        if sk == 0:
            out[q_start:q_end].zero_()
            lse[:, q_start:q_end].fill_(float("inf"))
            continue

        qh = q[q_start:q_end].float().permute(1, 0, 2)  # [Hq, sq, hd]
        kh = _expand_kv_heads(k[k_start:k_end], q_heads).float().permute(1, 0, 2)
        vh = _expand_kv_heads(v[k_start:k_end], q_heads).float().permute(1, 0, 2)

        scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale  # [Hq, sq, sk]
        if softcap and softcap > 0.0:
            scores = float(softcap) * torch.tanh(scores / float(softcap))
        alibi = _segment_alibi_bias(alibi_slopes, b_idx, q_heads, sq, sk, q.device)
        if alibi is not None:
            scores = scores + alibi

        keep = _build_keep_mask(sq, sk, causal, wl, wr, q.device)  # [sq, sk]
        scores_masked = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
        row_max = scores_masked.amax(dim=-1, keepdim=True)  # [Hq, sq, 1]
        all_masked = torch.isinf(row_max) & (row_max < 0)

        safe_max = torch.where(all_masked, torch.zeros_like(row_max), row_max)
        exp_scores = torch.exp(scores_masked - safe_max)
        exp_scores = torch.where(all_masked, torch.zeros_like(exp_scores), exp_scores)
        denom = exp_scores.sum(dim=-1, keepdim=True)  # [Hq, sq, 1]

        seg_lse = safe_max.squeeze(-1) + torch.log(
            torch.where(all_masked.squeeze(-1), torch.ones_like(denom.squeeze(-1)), denom.squeeze(-1))
        )
        seg_lse = torch.where(
            all_masked.squeeze(-1),
            torch.full_like(seg_lse, float("inf")),
            seg_lse,
        )
        probs = torch.where(all_masked, torch.zeros_like(exp_scores), exp_scores / denom.clamp_min(1e-30))
        seg_out = torch.matmul(probs, vh).permute(1, 0, 2).to(q.dtype)

        out[q_start:q_end] = seg_out
        lse[:, q_start:q_end] = seg_lse

    return out, lse, None, None


def torch_flash_attn_varlen_backward(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dq: Optional[Tensor],
    dk: Optional[Tensor],
    dv: Optional[Tensor],
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    deterministic: bool = False,
    rng_state: Optional[Tensor] = None,
    zero_tensors: bool = False,
    window_size: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Pure-PyTorch equivalent of ``_flash_attn_varlen_backward``."""
    if window_size is not None:
        window_size_left, window_size_right = window_size

    total_q, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    scale = (head_dim ** -0.5) if softmax_scale is None else float(softmax_scale)
    causal, wl, wr = _normalize_window(
        causal,
        window_size_left,
        window_size_right,
        int(max_seqlen_q),
        int(max_seqlen_k),
    )

    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)

    dq.zero_()
    dk.zero_()
    dv.zero_()
    softmax_d = torch.zeros((q_heads, total_q), dtype=torch.float32, device=q.device)

    num_seqs = cu_seqlens_q.numel() - 1
    q_bounds = cu_seqlens_q.tolist()
    k_bounds = cu_seqlens_k.tolist()

    for b_idx in range(num_seqs):
        q_start, q_end = int(q_bounds[b_idx]), int(q_bounds[b_idx + 1])
        k_start, k_end = int(k_bounds[b_idx]), int(k_bounds[b_idx + 1])
        sq = q_end - q_start
        sk = k_end - k_start
        if sq == 0 or sk == 0:
            continue

        qh = q[q_start:q_end].float().permute(1, 0, 2)  # [Hq, sq, hd]
        kh = _expand_kv_heads(k[k_start:k_end], q_heads).float().permute(1, 0, 2)
        vh = _expand_kv_heads(v[k_start:k_end], q_heads).float().permute(1, 0, 2)
        oh = out[q_start:q_end].float().permute(1, 0, 2)
        doh = dout[q_start:q_end].float().permute(1, 0, 2)
        seg_lse = softmax_lse[:, q_start:q_end].float().unsqueeze(-1)  # [Hq, sq, 1]

        raw_scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
        if softcap and softcap > 0.0:
            tanh_val = torch.tanh(raw_scores / float(softcap))
            scores = float(softcap) * tanh_val
        else:
            tanh_val = None
            scores = raw_scores
        alibi = _segment_alibi_bias(alibi_slopes, b_idx, q_heads, sq, sk, q.device)
        if alibi is not None:
            scores = scores + alibi

        keep = _build_keep_mask(sq, sk, causal, wl, wr, q.device)  # [sq, sk]
        all_masked = torch.isinf(seg_lse) & (seg_lse > 0)
        probs = torch.where(
            keep.unsqueeze(0) & (~all_masked),
            torch.exp(scores - torch.where(all_masked, torch.zeros_like(seg_lse), seg_lse)),
            torch.zeros_like(scores),
        )

        d_row = (doh * oh).sum(dim=-1, keepdim=True)  # [Hq, sq, 1]
        softmax_d[:, q_start:q_end] = d_row.squeeze(-1)

        dvh = torch.matmul(probs.transpose(-1, -2), doh)  # [Hq, sk, vd]
        dp = torch.matmul(doh, vh.transpose(-1, -2))  # [Hq, sq, sk]
        ds = probs * (dp - d_row)
        if tanh_val is not None:
            ds = ds * (1.0 - tanh_val * tanh_val)

        dqh = torch.matmul(ds, kh) * scale  # [Hq, sq, hd]
        dkh = torch.matmul(ds.transpose(-1, -2), qh) * scale  # [Hq, sk, hd]

        dq[q_start:q_end] += dqh.permute(1, 0, 2).to(q.dtype)
        dk[k_start:k_end] += _reduce_kv_grad(dkh.permute(1, 0, 2), kv_heads).to(k.dtype)
        dv[k_start:k_end] += _reduce_kv_grad(dvh.permute(1, 0, 2), kv_heads).to(v.dtype)

    return softmax_d


class TorchFlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float,
        softmax_scale: Optional[float],
        causal: bool,
        window_size: Tuple[int, int],
        softcap: float,
        alibi_slopes: Optional[Tensor],
        deterministic: bool,
        return_softmax: bool,
    ):
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        out, softmax_lse, _, _ = torch_flash_attn_varlen_forward(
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
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=False,
        )
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, alibi_slopes)
        ctx.max_seqlen_q = int(max_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.dropout_p = float(dropout_p)
        ctx.softmax_scale = float(softmax_scale)
        ctx.causal = bool(causal)
        ctx.window_size = (int(window_size[0]), int(window_size[1]))
        ctx.softcap = float(softcap)
        ctx.deterministic = bool(deterministic)
        if return_softmax:
            return out, softmax_lse, None
        return out

    @staticmethod
    def backward(ctx, dout: Tensor, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, alibi_slopes = ctx.saved_tensors
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch_flash_attn_varlen_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            dropout_p=ctx.dropout_p,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=ctx.window_size[0],
            window_size_right=ctx.window_size[1],
            softcap=ctx.softcap,
            alibi_slopes=alibi_slopes,
            deterministic=ctx.deterministic,
        )
        return (dq, dk, dv) + (None,) * 12


def torch_flash_attn_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[Tensor] = None,
):
    """Drop-in CPU/fallback replacement for ``flash_attn.flash_attn_varlen_func``."""
    if block_table is not None:
        raise NotImplementedError("block_table is not supported in CPU varlen fallback.")
    return TorchFlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        float(dropout_p),
        softmax_scale,
        bool(causal),
        (int(window_size[0]), int(window_size[1])),
        float(softcap),
        alibi_slopes,
        bool(deterministic),
        bool(return_attn_probs),
    )


def torch_flash_attn_forward_4d(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    return_softmax: bool = False,
    window_size: Optional[Tuple[int, int]] = None,
):
    """Pure-PyTorch equivalent of 4D ``_flash_attn_forward``."""
    if window_size is not None:
        window_size_left, window_size_right = window_size
    bsz, sq, qh, hd = q.shape
    _, sk, kh, vd = v.shape[0], k.shape[1], k.shape[2], v.shape[3]
    cu_q = torch.arange(0, (bsz + 1) * sq, step=sq, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (bsz + 1) * sk, step=sk, dtype=torch.int32, device=k.device)
    out_3d, lse_2d, _, _ = torch_flash_attn_varlen_forward(
        q.reshape(bsz * sq, qh, hd),
        k.reshape(bsz * sk, kh, hd),
        v.reshape(bsz * sk, kh, vd),
        cu_q,
        cu_k,
        sq,
        sk,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_softmax=return_softmax,
    )
    out_4d = out_3d.view(bsz, sq, qh, vd)
    lse_3d = lse_2d.view(qh, bsz, sq).permute(1, 0, 2).contiguous()
    return out_4d, lse_3d, None, None


def torch_flash_attn_backward_4d(
    dout: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    deterministic: bool = False,
    rng_state: Optional[Tensor] = None,
    window_size: Optional[Tuple[int, int]] = None,
):
    """Pure-PyTorch equivalent of 4D ``_flash_attn_backward``."""
    if window_size is not None:
        window_size_left, window_size_right = window_size
    bsz, sq, qh, hd = q.shape
    sk, kh, vd = k.shape[1], k.shape[2], v.shape[3]
    cu_q = torch.arange(0, (bsz + 1) * sq, step=sq, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (bsz + 1) * sk, step=sk, dtype=torch.int32, device=k.device)
    dq_3d = torch.empty((bsz * sq, qh, hd), dtype=q.dtype, device=q.device)
    dk_3d = torch.empty((bsz * sk, kh, hd), dtype=k.dtype, device=k.device)
    dv_3d = torch.empty((bsz * sk, kh, vd), dtype=v.dtype, device=v.device)
    lse_2d = softmax_lse.permute(1, 0, 2).reshape(qh, bsz * sq)
    sd = torch_flash_attn_varlen_backward(
        dout.reshape(bsz * sq, qh, vd),
        q.reshape(bsz * sq, qh, hd),
        k.reshape(bsz * sk, kh, hd),
        v.reshape(bsz * sk, kh, vd),
        out.reshape(bsz * sq, qh, vd),
        lse_2d,
        dq_3d,
        dk_3d,
        dv_3d,
        cu_q,
        cu_k,
        sq,
        sk,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
    )
    dq.copy_(dq_3d.view_as(dq))
    dk.copy_(dk_3d.view_as(dk))
    dv.copy_(dv_3d.view_as(dv))
    return sd.view(qh, bsz, sq).permute(1, 0, 2).contiguous()


def torch_flash_attn_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Drop-in CPU/fallback replacement for 4D ``flash_attn.flash_attn_func``."""
    bsz, sq, qh, hd = q.shape
    sk, kh, vd = k.shape[1], k.shape[2], v.shape[3]
    cu_q = torch.arange(0, (bsz + 1) * sq, step=sq, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (bsz + 1) * sk, step=sk, dtype=torch.int32, device=k.device)
    res = torch_flash_attn_varlen_func(
        q.reshape(bsz * sq, qh, hd),
        k.reshape(bsz * sk, kh, hd),
        v.reshape(bsz * sk, kh, vd),
        cu_q,
        cu_k,
        sq,
        sk,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )
    if return_attn_probs:
        out_3d, lse_2d, probs = res
        return (
            out_3d.view(bsz, sq, qh, vd),
            lse_2d.view(qh, bsz, sq).permute(1, 0, 2).contiguous(),
            probs,
        )
    return res.view(bsz, sq, qh, vd)
