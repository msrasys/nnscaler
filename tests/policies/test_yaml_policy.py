#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import ast
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
from nnscaler.parallel import ComputeConfig, parallelize
from nnscaler.policies import (
    OpPartition,
    build_op_plans,
    from_yaml,
    get_pas_ops,
    load_policy_spec,
)
from nnscaler.utils import first
from tests.utils import replace_all_device_with


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.up = nn.Linear(dim, dim * 2, bias=False)
        self.down = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x):
        return x + self.down(F.relu(self.up(x)))


class TinyPipelineModel(nn.Module):
    def __init__(self, nlayers: int = 4, dim: int = 8, loop_first: int = 1):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock(dim) for _ in range(nlayers)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.loop_first = loop_first

    def forward(self, x):
        x = x * 1.0  # preamble op
        for _ in range(self.loop_first):
            for layer in self.layers[:2]:
                x = layer(x)
        x = x + 0.5  # between-unit op
        for layer in self.layers[2:]:
            x = layer(x)
        return self.head(x).sum()


@replace_all_device_with('cpu')
def test_pas_yaml_pp_tp_recompute_and_offload_e2e(tmp_path):
    """End-to-end compile via pas_policy='yaml' combining PP + TP + recompute + offload."""
    yaml_text = """
version: 1
pipeline:
  unit:
    module_type: TinyBlock
  counts: [2, 2]
  non_unit:
    between: follow_prev
    tail: last_stage
tensor:
  rules:
    - match:
        input_param:
          input: 1
          name: "**.down.weight"
      partition:
        input: 1
        dim: 1
memory:
  - match:
      module_type: TinyBlock
      calls: "0:2"
    mode: recompute
  - match:
      module_type: TinyBlock
      calls: "2:4"
    mode: offload
explain: true
"""
    plan_file = tmp_path / 'plan.yaml'
    plan_file.write_text(yaml_text, encoding='utf-8')

    cfg = ComputeConfig(
        plan_ngpus=4,
        runtime_ngpus=4,
        use_end2end=True,
        pas_config={
            'plan_path': str(plan_file),
            'pipeline_size': 2,
            'pipeline_nmicros': 4,
            'pipeline_scheduler': '1f1b',
        },
    )
    parallelize(
        TinyPipelineModel(nlayers=4),
        {'x': torch.randn(2, 8, requires_grad=True)},
        'yaml',
        cfg,
        gen_savedir=tmp_path / 'gen',
        load_module=False,
    )

    # Stage 0 ranks (0, 1) have 2 recomputed TinyBlocks; Stage 1 ranks (2, 3) have 2 offloaded TinyBlocks
    gencode0 = first((tmp_path / 'gen').rglob('gencode0.py')).read_text()
    gencode2 = first((tmp_path / 'gen').rglob('gencode2.py')).read_text()

    recomputes0 = [
        node for node in ast.walk(ast.parse(gencode0))
        if isinstance(node, ast.FunctionDef) and node.name.startswith('recompute')
    ]
    assert len(recomputes0) == 2
    assert gencode0.count('with self.cpu_offloading_hooks():') == 0

    assert gencode2.count('with self.cpu_offloading_hooks():') == 2


@replace_all_device_with('cpu')
def test_vpp_counts_shared_module_rank_check_and_between_policy(tmp_path):
    """2D VPP counts on universal-loop repeated blocks validates physical rank colocation."""
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    # 2 loops * 2 layers + 2 tail layers = 6 TinyBlock calls total
    traced = to_fx_graph(TinyPipelineModel(nlayers=4, loop_first=2), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)

    cfg = ComputeConfig(
        plan_ngpus=2,
        runtime_ngpus=2,
        use_end2end=True,
        pas_config={'pipeline_size': 2, 'pipeline_nmicros': 4},
    )

    # Valid VPP: layers.0 on stage 0 & 2 (rank 0), layers.1 on stage 1 & 3 (rank 1)
    good_spec = load_policy_spec({
        'pipeline': {
            'unit': {'module_type': 'TinyBlock'},
            'counts': [[1, 1], [1, 1], [1, 1]],
            'non_unit': {'between': 'follow_prev', 'tail': 'last_stage'},
            'check': {'shared_module_same_rank': True},
        }
    })
    plans, report = build_op_plans(graph, cfg, good_spec)
    assert 'nstages=6' in report
    assert {p.stage_id for p in plans} == set(range(6))

    # Misaligned VPP: layers.1 placed on different physical ranks across loops -> rejected
    bad_spec = load_policy_spec({
        'pipeline': {
            'unit': {'module_type': 'TinyBlock'},
            'counts': [[2, 0], [1, 1], [1, 1]],
            'check': {'shared_module_same_rank': True},
        }
    })
    with pytest.raises(ValueError, match='empty intermediate stages'):
        build_op_plans(graph, cfg, bad_spec)

    bad_rank_spec = load_policy_spec({
        'pipeline': {
            'unit': {'module_type': 'TinyBlock'},
            'counts': [[1, 1], [2, 1], [1, 0]],
            'check': {'shared_module_same_rank': True},
        }
    })
    with pytest.raises(ValueError, match='different physical ranks'):
        build_op_plans(graph, cfg, bad_rank_spec)


@replace_all_device_with('cpu')
def test_pipeline_boundaries_and_hook_preservation(tmp_path):
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    traced = to_fx_graph(TinyPipelineModel(nlayers=4), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    ops = get_pas_ops(graph)

    def _dummy_hook(module, meta, inputs, kwargs, output):
        pass

    # Attach an existing post_hook on the first relu op
    first_relu = first(op for op in ops if op.name == 'relu')
    first_relu.post_hook = _dummy_hook
    first_relu.hook_meta = {'tag': 'keep_me'}

    spec = load_policy_spec({
        'pipeline': {
            'boundaries': [
                {'module_path': 'layers.2.**'},
            ],
        },
        'memory': [
            {'match': {'module_type': 'TinyBlock', 'stages': [0]}, 'mode': 'recompute'},
        ],
    })
    cfg = ComputeConfig(plan_ngpus=2, runtime_ngpus=2, use_end2end=True, pas_config={'pipeline_size': 2})
    plans, report = build_op_plans(graph, cfg, spec)

    plan_by_op = {p.op: p for p in plans}
    assert {p.stage_id for p in plans} == {0, 1}
    # Pre-existing hook is preserved, and hooked op is skipped by recompute
    assert plan_by_op[first_relu].post_hook is _dummy_hook
    assert plan_by_op[first_relu].hook_meta == {'tag': 'keep_me'}
    assert plan_by_op[first_relu].recompute_id == -1
    assert 'skipped_hook_ops=1' in report


@replace_all_device_with('cpu')
def test_validation_unmatched_rule_and_optional(tmp_path):
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    traced = to_fx_graph(TinyPipelineModel(nlayers=2), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    cfg = ComputeConfig(plan_ngpus=2, runtime_ngpus=2)

    strict_spec = load_policy_spec({
        'tensor': {
            'rules': [
                {'match': {'module_type': 'NonExistent'}, 'partition': {'input': 0, 'dim': 0}},
            ]
        }
    })
    with pytest.raises(ValueError, match='matched 0 operators'):
        build_op_plans(graph, cfg, strict_spec)

    optional_spec = load_policy_spec({
        'tensor': {
            'rules': [
                {
                    'match': {'module_type': 'NonExistent'},
                    'partition': {'input': 0, 'dim': 0},
                    'optional': True,
                }
            ]
        }
    })
    plans, _ = build_op_plans(graph, cfg, optional_spec)
    assert all(p.partition is None for p in plans)


def test_yaml_extends_compact_partition_and_strict_mode(tmp_path):
    """Test YAML extends inheritance, compact [input, dim] syntax, and tensor.strict."""
    base_file = tmp_path / 'base.yaml'
    base_file.write_text(
        """
version: 1
tensor:
  strict: false
  rules:
    - match: { module_type: NonExistentInBase }
      partition: [0, 0]
    - match: { input_param: { input: 1, name: "**.down.weight" } }
      partition: [1, 1]
memory:
  - match: { module_type: TinyBlock, calls: "0:2" }
    mode: recompute
""",
        encoding='utf-8',
    )
    child_file = tmp_path / 'child.yaml'
    child_file.write_text(
        """
extends: ./base.yaml
pipeline:
  unit: { module_type: TinyBlock }
  counts: [2, 2]
memory:
  - match: { module_type: TinyBlock, calls: "2:4" }
    mode: offload
""",
        encoding='utf-8',
    )

    spec = load_policy_spec(child_file)
    assert spec.pipeline is not None and spec.pipeline.counts == [2, 2]
    assert spec.tensor is not None and spec.tensor.strict is False
    assert len(spec.tensor.rules) == 2
    assert spec.tensor.rules[1].partition == OpPartition(input=1, dim=1)
    assert [m.mode for m in spec.memory] == ['recompute', 'offload']

    # Verify child compiles cleanly through build_op_plans
    with replace_all_device_with('cpu'):
        inputs = {'x': torch.randn(2, 8, requires_grad=True)}
        traced = to_fx_graph(TinyPipelineModel(nlayers=4), inputs)
        graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
        cfg = ComputeConfig(plan_ngpus=4, runtime_ngpus=4, use_end2end=True, pas_config={'pipeline_size': 2})
        plans, _ = build_op_plans(graph, cfg, spec)
        down_plans = [p for p in plans if p.op.name == 'linear' and p.op.input(1).name.endswith('down.weight')]
        up_plans = [p for p in plans if p.op.name == 'linear' and p.op.input(1).name.endswith('up.weight')]
        assert all(p.partition == OpPartition(input=1, dim=1) for p in down_plans)
        assert all(p.partition == OpPartition(input=1, dim=0) for p in up_plans)

    # Cyclic extends must raise ValueError
    cyc_a = tmp_path / 'a.yaml'
    cyc_b = tmp_path / 'b.yaml'
    cyc_a.write_text('extends: ./b.yaml\n', encoding='utf-8')
    cyc_b.write_text('extends: ./a.yaml\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Cyclic YAML extends'):
        load_policy_spec(cyc_a)


@replace_all_device_with('cpu')
def test_memory_allow_hooks_whitelist_and_hook_attribute(tmp_path):
    """Recompute allows hooks marked with allow_recompute=True or listed in allow_hooks."""
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    traced = to_fx_graph(TinyPipelineModel(nlayers=2), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    ops = get_pas_ops(graph)

    def diag_printer(module, meta, inputs, kwargs, output):
        pass

    def safe_attr_hook(module, meta, inputs, kwargs, output):
        pass

    safe_attr_hook.allow_recompute = True

    def unsafe_hook(module, meta, inputs, kwargs, output):
        pass

    relus = [op for op in ops if op.name == 'relu']
    adds = [op for op in ops if op.name == 'add']
    relus[0].post_hook = diag_printer
    relus[1].post_hook = safe_attr_hook
    adds[0].post_hook = unsafe_hook

    spec = load_policy_spec({
        'memory': [
            {
                'match': {'module_type': 'TinyBlock'},
                'mode': 'recompute',
                'allow_hooks': ['diag_printer'],
            }
        ]
    })
    cfg = ComputeConfig(plan_ngpus=1, runtime_ngpus=1)
    plans, report = build_op_plans(graph, cfg, spec)
    plan_by_op = {p.op: p for p in plans}

    assert plan_by_op[relus[0]].recompute_id >= 0  # whitelisted by name
    assert plan_by_op[relus[1]].recompute_id >= 0  # allowed via hook.allow_recompute = True
    assert plan_by_op[adds[0]].recompute_id == -1  # unsafe hook still skipped
    assert 'skipped_hook_ops=1' in report


def test_yaml_schema_rejects_unknown_keys_and_bad_version():
    with pytest.raises(ValueError, match='Unknown keys'):
        load_policy_spec({'version': 1, 'unknown_section': {}})

    with pytest.raises(ValueError, match='Unsupported policy spec version'):
        load_policy_spec({'version': 2})

    with pytest.raises(ValueError, match="exactly one of 'partition' or 'allowed'"):
        load_policy_spec({
            'tensor': {
                'rules': [
                    {'match': {'module_type': 'Block'}},
                ]
            }
        })
