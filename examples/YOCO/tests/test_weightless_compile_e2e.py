#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Weightless meta compilation + 5-gate static IR & AST verification across all 6 official YOCO models."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

import nnscaler
from examples.YOCO.compile import compile_yoco
from examples.YOCO.configs.model_configs import get_preset_config


@pytest.mark.parametrize(
    "preset,strategy_name,seq_len",
    [
        ("yoco-1.3b", "yoco_cp4", 2048),
        ("yoco-2b", "yoco_dense_cp2_tp2", 1024),
        ("yoco-3b", "yoco_dense_cp2_tp2", 2048),
        ("yoco-8b", "yoco_dense_cp4_tp4", 4096),
        ("yoco-moe-a0.4b", "yoco_moe_cp2_ep2", 1024),
        ("yoco-moe-a2b", "yoco_moe_cp4_ep4", 4096),
        ("yoco-3b", "yoco_pp2_cp2", 2048),
    ],
)
def test_yoco_frontier_weightless_compile_5_gates(
    tmp_path: Path,
    preset: str,
    strategy_name: str,
    seq_len: int,
):
    repo_root = Path(nnscaler.__file__).resolve().parent.parent
    strategy_path = repo_root / "examples" / "YOCO" / "strategies" / f"{strategy_name}.json"
    cfg = get_preset_config(preset)
    out_dir = tmp_path / f"{preset}_{strategy_name}"

    manifest = compile_yoco(
        preset,
        strategy_path,
        out_dir,
        batch_size=2,
        seq_len=seq_len,
        packed_varlen=True,
        weightless=True,
        dtype=torch.bfloat16,
    )

    pre = manifest["pre_pas_summary"]
    post_cg = manifest["codegen_validation"]
    # Gate 1: Zero opaque forward tensor ops
    assert pre["num_opaque_fw_ops"] == 0
    # Gate 2: Zero dynamic shape tensors
    assert pre["num_dynamic_tensors"] == 0
    # Gate 3: Zero mean CE bottlenecks
    assert pre["num_mean_ce_bottlenecks"] == 0
    # Gate 4: Exact architectural rule hit counts
    hit_counts = manifest["policy_report"]["rule_hit_counts"]
    if strategy_name in ("yoco_cp4", "yoco_pp2_cp2"):
        assert sum(hit_counts.values()) > 0
    else:
        assert hit_counts.get("lm_head_vocab_tp", 0) == 1
        assert hit_counts.get("embed_vocab_tp", 0) == 1
        assert hit_counts.get("self_swa_cp_tp", 0) == cfg.num_self_layers
        assert hit_counts.get("cross_zigzag_cp_tp", 0) == cfg.num_cross_layers
        if cfg.is_moe:
            assert hit_counts.get("moe_experts_ep", 0) == cfg.num_hidden_layers
    # Gate 5: 100% rank codegen + AST _train_step / _infer_step verification
    assert post_cg["found_gencode_files"] == post_cg["expected_ranks"]
    assert post_cg["all_ranks_present"] is True
    assert post_cg["all_steps_ast_clean"] is True
    for file_info in post_cg["files"]:
        assert not file_info["step_ast_check"]["undefined_names"], file_info
        assert not file_info["step_ast_check"]["mismatched_backward_calls"], file_info
