# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Stage 5 Zero-GPU Weightless End-to-End Compilation & Static IR/AST Audit Tests for Kimi."""

from __future__ import annotations

from pathlib import Path
import tempfile

from examples.Kimi.compile import compile_kimi
from examples.Kimi.configs import build_kimi_model
from examples.Kimi.policy import StrategyValidationError, load_strategy_config

STRATEGIES_DIR = Path(__file__).resolve().parent.parent / "strategies"


def _assert_zero_lean_audit_issues(build_dir: str | Path) -> None:
    from nnscaler_known_issues.examples_audit import audit

    res = audit(Path(build_dir))
    assert res["未定义的名字"] == [], f"Undefined names in gencode: {res}"
    assert not res["已知会出错的写法"], f"Bad patterns in gencode: {res}"
    assert res["读形状的通信"] == 0, f"Shape-read comms in gencode: {res}"
    assert not res["其他只管前向的通信"], f"Forward-only comms in gencode: {res}"


def _assert_clean_bundle(manifest: dict, expected_ranks: int) -> None:
    pre = manifest["pre_pas_summary"]
    assert pre["num_opaque_fw_ops"] == 0, f"Unexpected opaque ops: {pre}"
    assert pre["num_dynamic_tensors"] == 0, f"Unexpected dynamic tensors: {pre}"
    assert pre["num_mean_ce_bottlenecks"] == 0, f"Unexpected mean CE bottleneck: {pre}"
    assert pre["audit_passed"] is True

    rep = manifest["policy_report"]
    assert rep["warnings"] == [], f"Unexpected partition fallback warnings: {rep['warnings']}"

    cg = manifest["codegen_validation"]
    assert cg["all_ranks_present"] is True
    assert cg["found_gencode_files"] == expected_ranks


def test_strategy_validator_catches_indivisible_heads() -> None:
    bad_strat = load_strategy_config(STRATEGIES_DIR / "kimi_linear_48b_ep8_tp8.json")
    with tempfile.TemporaryDirectory() as td:
        try:
            compile_kimi("micro-kimi-linear", bad_strat, td, batch_size=2, seq_len=16, weightless=True)
        except (StrategyValidationError, RuntimeError) as exc:
            err_text = str(exc) + " " + str(exc.__cause__)
            assert "not divisible by tp_size=8" in err_text, err_text
            print("  [PASS] StrategyValidationError caught indivisible KDA/MLA heads (4 vs tp_size=8)")
            return
    raise AssertionError("Expected StrategyValidationError for 4 heads on tp_size=8")


def test_compile_micro_kimi_linear_expanded_etp4() -> None:
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "micro-kimi-linear",
            STRATEGIES_DIR / "kimi_linear_expanded_etp4.json",
            td,
            batch_size=2,
            seq_len=16,
            weightless=True,
        )
        _assert_clean_bundle(manifest, expected_ranks=4)
        hits = manifest["policy_report"]["rule_hit_counts"]
        assert hits["kda_conv1d_head_tp4"] == 9  # 3 KDA layers * 3 (Q, K, V)
        assert hits["kda_chunk_head_tp4"] == 3
        assert hits["mla_concat_kv_head_tp4"] == 1
        assert hits["moe_expanded_down_etp_row"] == 3
        assert hits["moe_expanded_gate_up_etp_col"] == 3
        print("  [PASS] micro-kimi-linear (3 KDA + 1 MLA, expand_moe=True, ETP=4) compiled cleanly")


def test_compile_full_kimi_linear_48b_ep8_tp8() -> None:
    """Full 27-layer Kimi-Linear-48B-A3B (20 KDA + 7 MLA, 256 experts) on 8 GPUs."""
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "kimi-linear-48b",
            STRATEGIES_DIR / "kimi_linear_48b_ep8_tp8.json",
            td,
            batch_size=2,
            seq_len=64,
            weightless=True,
        )
        _assert_clean_bundle(manifest, expected_ranks=8)
        hits = manifest["policy_report"]["rule_hit_counts"]
        assert hits["lm_head_vocab_tp"] == 1
        assert hits["kda_conv1d_head_tp"] == 21 * 3  # 21 KDA layers (layers 0..26 except 3,7,11,15,19,23)
        assert hits["kda_chunk_head_tp"] == 21
        assert hits["mla_concat_kv_head_tp"] == 6
        assert hits["mla_sdpa_head_tp"] == 6
        assert hits["moe_experts_ep"] == 26
        total_params = manifest["pre_pas_summary"]["total_parameter_elements"]
        assert total_params > 40_000_000_000, f"Expected ~48B params, got {total_params}"
        print(
            f"  [PASS] Full Kimi-Linear-48B-A3B (27L: 21 KDA + 6 MLA, 256E, {total_params / 1e9:.2f}B params) "
            f"EP=8/TP=8 compiled in {manifest['model_meta']['compile_walltime_sec']}s"
        )


def test_compile_full_kimi_linear_48b_pp2_ep4() -> None:
    """Full 27-layer Kimi-Linear-48B-A3B in PP=2 x EP/TP=4 on 8 GPUs."""
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "kimi-linear-48b",
            STRATEGIES_DIR / "kimi_linear_48b_ep4_pp2.json",
            td,
            batch_size=2,
            seq_len=64,
            weightless=True,
        )
        _assert_clean_bundle(manifest, expected_ranks=8)
        assert manifest["post_pas_summary"]["num_fw_segments"] == 2
        print(
            f"  [PASS] Full Kimi-Linear-48B-A3B (27L, PP=2 x EP/TP=4, 8 GPUs) "
            f"compiled in {manifest['model_meta']['compile_walltime_sec']}s"
        )


def test_compile_micro_kimi_k25_multimodal_tp4_ep4() -> None:
    """Multimodal Kimi-K2.5 VLM (ViT + DeepSeek-V3 MLA/MoE) compiled with pixel_values + image_grid_thw."""
    strat = load_strategy_config(STRATEGIES_DIR / "kimi_k25_ep8_pp4.json")
    strat.mesh.plan_ngpus = 4
    strat.mesh.runtime_ngpus = 4
    strat.mesh.pipeline_nstages = 1
    strat.mesh.pipeline_size = 1
    strat.mesh.pipeline_nmicros = 1
    strat.stage_splits = []
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "micro-kimi-k25",
            strat,
            td,
            batch_size=2,
            seq_len=16,
            multimodal=True,
            weightless=True,
        )
        _assert_clean_bundle(manifest, expected_ranks=4)
        hits = manifest["policy_report"]["rule_hit_counts"]
        assert hits["vision_varlen_sdpa_head_tp8"] == 2
        assert hits["mla_concat_kv_head_tp8"] == 2
        assert hits["moe_experts_ep8"] == 1
        print("  [PASS] micro-kimi-k25 Multimodal VLM (ViT + DeepSeek-V3 MLA/MoE, TP=4/EP=4) compiled cleanly")


def test_compile_frontier_kimi_k25_1t_scale_pp4_ep8() -> None:
    """1T-class Kimi-K2.5 VLM (27L ViT + 384-expert DeepSeek-V3 text, 8L slice, PP=4 x EP/TP=8, 32 GPUs)."""
    strat = load_strategy_config(STRATEGIES_DIR / "kimi_k25_ep8_pp4.json")
    strat.stage_splits = [
        type(strat.stage_splits[0])(layers="0..1", stage_id=0),
        type(strat.stage_splits[0])(layers="2..3", stage_id=1),
        type(strat.stage_splits[0])(layers="4..5", stage_id=2),
        type(strat.stage_splits[0])(layers="6..7", stage_id=3),
    ]
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "kimi-k2.5",
            strat,
            td,
            batch_size=2,
            seq_len=32,
            multimodal=True,
            weightless=True,
            num_layers_override=8,
        )
        _assert_clean_bundle(manifest, expected_ranks=32)
        hits = manifest["policy_report"]["rule_hit_counts"]
        assert hits["vision_varlen_sdpa_head_tp8"] == 27
        assert hits["mla_concat_kv_head_tp8"] == 8
        assert hits["moe_experts_ep8"] == 7
        assert manifest["post_pas_summary"]["num_fw_segments"] == 4
        print(
            f"  [PASS] Kimi-K2.5 1T-class VLM (27L ViT + 8L 384E text, PP=4xEP/TP=8, 32 GPUs) "
            f"compiled in {manifest['model_meta']['compile_walltime_sec']}s"
        )


def test_compile_frontier_kimi_k2_1t_pp4_ep8() -> None:
    """1T-A32B Kimi-K2 Text MoE (384-expert DeepSeek-V3 YaRN MLA, 8L slice, PP=4 x EP/TP=8, 32 GPUs)."""
    strat = load_strategy_config(STRATEGIES_DIR / "kimi_k2_ep8_pp4.json")
    strat.stage_splits = [
        type(strat.stage_splits[0])(layers="0..1", stage_id=0),
        type(strat.stage_splits[0])(layers="2..3", stage_id=1),
        type(strat.stage_splits[0])(layers="4..5", stage_id=2),
        type(strat.stage_splits[0])(layers="6..7", stage_id=3),
    ]
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "kimi-k2",
            strat,
            td,
            batch_size=2,
            seq_len=32,
            multimodal=False,
            weightless=True,
            num_layers_override=8,
        )
        _assert_clean_bundle(manifest, expected_ranks=32)
        hits = manifest["policy_report"]["rule_hit_counts"]
        assert hits["lm_head_vocab_tp8"] == 1
        assert hits["mla_concat_kv_head_tp8"] == 8
        assert hits["mla_sdpa_head_tp8"] == 8
        assert hits["moe_experts_ep8"] == 7
        assert manifest["post_pas_summary"]["num_fw_segments"] == 4
        print(
            f"  [PASS] Kimi-K2 1T-A32B Text MoE (8L 384E YaRN MLA, PP=4xEP/TP=8, 32 GPUs) "
            f"compiled in {manifest['model_meta']['compile_walltime_sec']}s"
        )


def test_compile_micro_kimi_k3_and_k31_pro_tp4_ep4_and_pp2() -> None:
    """Compile micro-kimi-k3, micro-kimi-k31-pro (DSA), and multimodal micro-kimi-k3-vl (TP4/EP4 + PP2)."""
    for preset, mm in (
        ("micro-kimi-k3", False),
        ("micro-kimi-k31-pro", False),
        ("micro-kimi-k3-vl", True),
    ):
        with tempfile.TemporaryDirectory() as td:
            manifest = compile_kimi(
                preset,
                STRATEGIES_DIR / "kimi_k3_ep4_tp4.json",
                td,
                batch_size=2,
                seq_len=16,
                multimodal=mm,
                weightless=True,
            )
            _assert_clean_bundle(manifest, expected_ranks=4)
            hits = manifest["policy_report"]["rule_hit_counts"]
            assert hits["kda_short_conv_head_tp4"] == 4 * 3
            assert hits["kda_forget_gate_head_tp4"] == 4
            assert hits["kda_chunk_head_tp4"] == 4
            assert hits["mla_concat_kv_head_tp4"] == 2
            assert hits["latent_moe_experts_ep4"] == 5
            if mm:
                assert hits["vision_varlen_sdpa_head_tp4"] == 2
            _assert_zero_lean_audit_issues(td)

    # Verify PP=2 on multimodal `micro-kimi-k3-vl` (stages cross-layer `(prefix_sum, block_residual)`!)
    pp_strat = load_strategy_config(STRATEGIES_DIR / "kimi_k3_ep8_pp4.json")
    pp_strat.mesh.plan_ngpus = 4
    pp_strat.mesh.runtime_ngpus = 4
    pp_strat.mesh.pipeline_nstages = 2
    pp_strat.mesh.pipeline_size = 2
    pp_strat.mesh.pipeline_nmicros = 2
    pp_strat.stage_splits = [
        type(pp_strat.stage_splits[0])(layers="0..2", stage_id=0),
        type(pp_strat.stage_splits[0])(layers="3..5", stage_id=1),
    ]
    with tempfile.TemporaryDirectory() as td:
        manifest = compile_kimi(
            "micro-kimi-k3-vl",
            pp_strat,
            td,
            batch_size=2,
            seq_len=16,
            multimodal=True,
            weightless=True,
        )
        _assert_clean_bundle(manifest, expected_ranks=4)
        assert manifest["post_pas_summary"]["num_fw_segments"] == 2
        _assert_zero_lean_audit_issues(td)
    print("  [PASS] micro-kimi-k3 / micro-kimi-k31-pro (DSA) / micro-kimi-k3-vl (TP4/EP4 + PP2) compiled & audited")


def test_compile_frontier_kimi_k26_and_k27_code_pp4_ep8() -> None:
    """1T-A32B Kimi-K2.6 & Kimi-K2.7-Code Multimodal VLMs (27L ViT + 384E YaRN MLA, PP=4 x EP/TP=8, 32 GPUs)."""
    for preset in ("kimi-k2.6", "kimi-k2.7-code"):
        strat = load_strategy_config(STRATEGIES_DIR / "kimi_k25_ep8_pp4.json")
        strat.stage_splits = [
            type(strat.stage_splits[0])(layers="0..1", stage_id=0),
            type(strat.stage_splits[0])(layers="2..3", stage_id=1),
            type(strat.stage_splits[0])(layers="4..5", stage_id=2),
            type(strat.stage_splits[0])(layers="6..7", stage_id=3),
        ]
        with tempfile.TemporaryDirectory() as td:
            manifest = compile_kimi(
                preset,
                strat,
                td,
                batch_size=2,
                seq_len=32,
                multimodal=True,
                weightless=True,
                num_layers_override=8,
            )
            _assert_clean_bundle(manifest, expected_ranks=32)
            hits = manifest["policy_report"]["rule_hit_counts"]
            assert hits["vision_varlen_sdpa_head_tp8"] == 27
            assert hits["mla_concat_kv_head_tp8"] == 8
            assert hits["moe_experts_ep8"] == 7
            assert manifest["post_pas_summary"]["num_fw_segments"] == 4
            _assert_zero_lean_audit_issues(td)
            print(
                f"  [PASS] {preset} 1T-A32B VLM (27L ViT + 8L 384E text, PP=4xEP/TP=8, 32 GPUs) "
                f"compiled in {manifest['model_meta']['compile_walltime_sec']}s"
            )


def test_compile_frontier_kimi_k3_and_k31_pro_2p8t_pp4_ep8() -> None:
    """2.8T-A104B Kimi-K3 & Kimi-K3.1-Pro (DSA) VLMs (27L MoonViT-V2 + 896E LatentMoE + Block-AttnRes, PP=4xEP/TP=8, 32 GPUs)."""
    # Verify full 93-layer meta parameter count (~2.8T)
    for preset in ("kimi-k3", "kimi-k3.1-pro"):
        full_meta = build_kimi_model(preset, weightless=True)
        n_params = sum(p.numel() for p in full_meta.parameters())
        assert n_params > 2_750_000_000_000, f"Expected ~2.8T params for {preset}, got {n_params}"

        strat = load_strategy_config(STRATEGIES_DIR / "kimi_k3_ep8_pp4.json")
        # 16-layer slice crosses `attn_res_block_size=12` at layer 12 AND exercises KDA + Gated-MLA/DSA + 896E LatentMoE
        strat.stage_splits = [
            type(strat.stage_splits[0])(layers="0..3", stage_id=0),
            type(strat.stage_splits[0])(layers="4..7", stage_id=1),
            type(strat.stage_splits[0])(layers="8..11", stage_id=2),
            type(strat.stage_splits[0])(layers="12..15", stage_id=3),
        ]
        with tempfile.TemporaryDirectory() as td:
            manifest = compile_kimi(
                preset,
                strat,
                td,
                batch_size=2,
                seq_len=32,
                multimodal=True,
                weightless=True,
                num_layers_override=16,
            )
            _assert_clean_bundle(manifest, expected_ranks=32)
            hits = manifest["policy_report"]["rule_hit_counts"]
            assert hits["lm_head_vocab_tp8"] == 1
            assert hits["vision_mlp_col_tp8"] == 27
            assert hits["vision_mlp_row_tp8"] == 27
            assert hits["kda_chunk_head_tp8"] == 12
            assert hits["mla_concat_kv_head_tp8"] == 4
            assert hits["latent_moe_experts_ep8"] == 15
            assert manifest["post_pas_summary"]["num_fw_segments"] == 4
            _assert_zero_lean_audit_issues(td)
            print(
                f"  [PASS] {preset} ({n_params / 1e12:.2f}T full meta, 27L MoonViT-V2 + 16L 896E LatentMoE slice, "
                f"PP=4xEP/TP=8, 32 GPUs) compiled in {manifest['model_meta']['compile_walltime_sec']}s"
            )


if __name__ == "__main__":
    print("=== Running Kimi Zero-GPU Weightless Compilation Suite ===")
    test_strategy_validator_catches_indivisible_heads()
    test_compile_micro_kimi_linear_expanded_etp4()
    test_compile_micro_kimi_k25_multimodal_tp4_ep4()
    test_compile_micro_kimi_k3_and_k31_pro_tp4_ep4_and_pp2()
    test_compile_full_kimi_linear_48b_ep8_tp8()
    test_compile_full_kimi_linear_48b_pp2_ep4()
    test_compile_frontier_kimi_k2_1t_pp4_ep8()
    test_compile_frontier_kimi_k25_1t_scale_pp4_ep8()
    test_compile_frontier_kimi_k26_and_k27_code_pp4_ep8()
    test_compile_frontier_kimi_k3_and_k31_pro_2p8t_pp4_ep8()
    print("=== ALL KIMI ZERO-GPU COMPILATION TESTS PASSED ===")
