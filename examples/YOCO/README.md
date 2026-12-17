# YOCO ("You Only Cache Once") Multi-GPU Training Adaptation for nnScaler

Hardware-decoupled adaptation and multi-GPU parallelization of the **YOCO** ("You Only Cache Once") Decoder-Decoder family (Dense + Sparse MoE) on `nnScaler`.

## Supported Model Presets

| Preset | Variant | Layers (`Self + Cross`) | `hidden_size` | `Q / KV / CrossQ` Heads (`head_dim`) | `sliding_window` | MoE (`E` / `top_k` / Shared) | Recommended Multi-GPU Strategies |
|---|---|---|---|---|---|---|---|
| `yoco-1.3b` | Dense (+`qk_norm`) | `14 + 14 = 28` | `2048` | `16 / 4 / 32` (`128`) | `512` | — | `yoco_cp4`, `yoco_dense_cp2_tp2`, `yoco_dense_tp4`, `yoco_pp2_cp2` |
| `yoco-2b` | Dense (+`qk_norm`) | `10 + 10 = 20` | `2560` | `20 / 4 / 40` (`128`) | `512` | — | `yoco_cp4`, `yoco_dense_cp2_tp2`, `yoco_pp2_cp2` |
| `yoco-3b` | Dense (+`qk_norm`, `headwise_glu`) | `10 + 10 = 20` | `3072` | `24 / 4 / 48` (`128`) | `512` | — | `yoco_cp4`, `yoco_dense_cp2_tp2`, `yoco_dense_tp4`, `yoco_pp2_cp2` |
| `yoco-8b` | Dense (+`qk_norm`) | `18 + 18 = 36` | `4096` | `32 / 4 / 64` (`128`) | `512` | — | `yoco_cp4`, `yoco_dense_cp2_tp2`, `yoco_dense_cp4_tp4`, `yoco_pp2_cp2` |
| `yoco-moe-a0.4b` | Sparse MoE + Shared Expert | `12 + 12 = 24` | `1024` | `16 / 4 / 16` (`64`) | `512` | `64 / 8 / 1` (`clamp=10`) | `yoco_cp4`, `yoco_moe_cp2_ep2`, `yoco_moe_cp4_ep4`, `yoco_moe_expanded_etp4`, `yoco_pp2_cp2` |
| `yoco-moe-a2b` | Sparse MoE + Shared Expert | `10 + 10 = 20` | `2560` | `20 / 4 / 20` (`128`) | `512` | `64 / 8 / 1` (`clamp=10`) | `yoco_cp4`, `yoco_moe_cp2_ep2`, `yoco_moe_cp4_ep4`, `yoco_moe_expanded_etp4`, `yoco_pp2_cp2` |

Micro presets (`micro-yoco-dense`, `micro-yoco-3b`, `micro-yoco-moe`) are also provided for `< 2s` CPU numerical parity and multi-rank collective training tests.

## Key Architectural & Parallelism Mechanisms

1. **Self-Decoder Context Parallelism (Ring Sliding-Window Attention)**:
   - Layers `0 .. L/2 - 1` replace eager causal sliding-window attention with `wrap_sliding_window_attn_func`, exchanging only `window_size` boundary KV tokens across neighboring CP ranks (`All-to-All`) instead of full sequence KV.
2. **Single Global KV Cache + Zigzag Cross-Decoder Context Parallelism**:
   - At the `Self-Decoder -> Cross-Decoder` boundary, `kv_norm -> cross_k_proj / cross_v_proj (+ RoPE)` materializes the single shared KV cache **once** in sequential token order across CP ranks.
   - `wrap_maybe_shuffle` balances `Cross-Decoder` hidden states into zigzag token blocks (`[i, 2*cp - 1 - i]`) once before layer `L/2`, `wrap_zigzag_allgather_attn_varlen_func(..., cp_sharded_kv=True)` runs differentiable `AllGather / ReduceScatter` on the shared KV cache across each CP subgroup, and `wrap_maybe_unshuffle` restores sequential order after layer `L - 1`.
3. **Sparse MoE Parallelism (`EP`, `ETP`, `CP × EP`)**:
   - L2-normalized router (`yoco_moe_route`), fused `EP` + `CP`-compatible grouped GEMM (`yoco_moe_grouped_gemm` with clamped SwiGLU `[-10, 10]`), opt-in expanded `ETP` (`yoco_moe_expanded_gate_up` / `yoco_moe_expanded_down`), and sigmoid-gated shared expert.
4. **2D `(TP / EP) × CP` and `PP × CP` Parallelism**:
   - `policy/json_pas.py` supports pure `CP`, pure `TP`/`ETP`, `PP × CP` (with Cross-Decoder stage-split protection or full shared-KV forwarding), and 2D `(outer=TP/EP, inner=CP)` hybrid parallelism backed by `nnScaler`'s 2D `(TP/EP) × CP` weight reducer generator.

## Quick Verification Commands

```bash
# Compile & run 5-gate static IR + AST verification (0 GPUs required)
python -m examples.YOCO.compile --preset yoco-3b --strategy examples/YOCO/strategies/yoco_dense_cp2_tp2.json --out-dir /tmp/yoco_out --weightless
python -m examples.YOCO.compile --preset yoco-moe-a2b --strategy examples/YOCO/strategies/yoco_moe_cp4_ep4.json --out-dir /tmp/yoco_moe_out --weightless

# Run CPU golden parity, 4-rank real collective CP/TP/EP/PP training parity, and frontier weightless compile suites
pytest --noconftest examples/YOCO/tests -q
```
