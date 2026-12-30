#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import ast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
from nnscaler.parallel import ComputeConfig, parallelize
from nnscaler.policies import OpPartition, from_yaml, get_pas_ops, load_spec
from nnscaler.utils import first
from tests.utils import replace_all_device_with


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 8, bias: bool = False):
        super().__init__()
        self.up = nn.Linear(dim, dim * 2, bias=False)
        self.down = nn.Linear(dim * 2, dim, bias=bias)

    def forward(self, x):
        return x + self.down(F.relu(self.up(x)))


class TinyModel(nn.Module):
    """``loops`` calls of layers[:2] (a universal loop), then the remaining layers."""

    def __init__(self, nlayers: int = 4, loops: int = 1, dim: int = 8, bias: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock(dim, bias) for _ in range(nlayers)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.loops = loops

    def forward(self, x):
        x = x * 1.0  # preamble
        for _ in range(self.loops):
            for layer in self.layers[:2]:
                x = layer(x)
        x = x + 0.5  # between units
        for layer in self.layers[2:]:
            x = layer(x)
        return self.head(x).sum()  # tail


def _trace(tmp_path, **model_kwargs):
    tmp_path.mkdir(exist_ok=True)
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    with replace_all_device_with('cpu'):
        traced = to_fx_graph(TinyModel(**model_kwargs), inputs)
        return to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)


def _cfg(plan_ngpus, **pas_config):
    return ComputeConfig(plan_ngpus, plan_ngpus, use_end2end=True, pas_config=pas_config)


def _block_calls(plans):
    """Plans of each TinyBlock call: (layer fqn, plans)."""
    calls = []
    for plan in plans:
        fqn = plan.op.get_module_fqn(TinyBlock)
        if not fqn:
            continue
        key = (fqn, plan.op.module_call_stack[fqn])
        if not calls or calls[-1][0] != key:
            calls.append((key, []))
        calls[-1][1].append(plan)
    return [(key[0], ps) for key, ps in calls]


MEGATRON_RULES = [
    {'match': {'param': '*.up.weight'}, 'partition': [1, 0]},
    {'match': {'param': '*.down.weight'}, 'partition': [1, 1]},
]
# Split every TinyBlock op along the batch dim of the first input.
BATCH = {'seed': {'module_type': 'TinyBlock', 'runs': 0, 'signature': '*linear'}, 'input': 0, 'dim': 0}


@replace_all_device_with('cpu')
def test_predefined_yaml_policy_vpp_tp_recompute_offload_e2e(tmp_path):
    policy_file = tmp_path / 'policy.yaml'
    policy_file.write_text("""
pipeline:
  unit: {module_type: TinyBlock}
  counts:          # one row per pass over the pipeline ranks, one count per rank
    - [1, 1]
    - [1, 1]
    - [1, 1]
partition:
  propagate:
    - {name: mlp, seed: {param: "*.up.weight"}, input: 1, dim: 0}
memory:
  rules:
    - {match: {module_path: "layers.[01]"}, mode: recompute}
    - {match: {module_type: TinyBlock}, mode: offload}
""")
    cfg = _cfg(
        4, spec=str(policy_file), pipeline_size=2,
        pipeline_nmicros=4, pipeline_scheduler='1f1b_interleaved',
    )
    parallelize(
        TinyModel(loops=2), {'x': torch.randn(2, 8, requires_grad=True)}, 'yaml', cfg,
        gen_savedir=tmp_path / 'gen', load_module=False,
    )
    # Rank 0 holds stages 0, 2, 4: two recomputed and one offloaded TinyBlock call.
    code = first((tmp_path / 'gen').rglob('gencode0.py')).read_text()
    recomputes = [
        node for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.FunctionDef) and node.name.startswith('recompute')
    ]
    assert len(recomputes) == 2
    assert code.count('with self.cpu_offloading_hooks():') == 1


def test_pipeline_stages_place_units_and_neighbors(tmp_path):
    graph = _trace(tmp_path, loops=2)
    policy = from_yaml({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [[1, 1], [1, 1], [1, 1]]}})
    plans = policy(graph, _cfg(2, pipeline_size=2))

    assert [(fqn, {p.stage_id for p in ps}) for fqn, ps in _block_calls(plans)] == [
        ('layers.0', {0}), ('layers.1', {1}), ('layers.0', {2}), ('layers.1', {3}),
        ('layers.2', {4}), ('layers.3', {5}),
    ]
    by_name = {}
    for plan in plans:
        if not plan.op.get_module_fqn(TinyBlock):
            by_name.setdefault(plan.op.name, plan.stage_id)
    assert by_name['mul'] == 0  # preamble joins the first stage
    assert by_name['add'] == 3  # between units: follows the previous unit
    assert by_name['linear'] == 5 and by_name['sum'] == 5  # tail: last stage

    # The last stage may hold only the tail.
    # A flat pipeline places the looped layers on several ranks, which must be allowed.
    flat = {'colocate_repeated_calls': False}
    policy = from_yaml({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [3, 3, 0], **flat}})
    plans = policy(graph, _cfg(3))
    assert [p.stage_id for p in plans if p.op.name == 'sum'] == [2]
    assert {p.stage_id for p in plans} == {0, 1, 2}
    # Ops of an excluded call follow the previous unit like any other non-unit op.
    policy = from_yaml({'pipeline': {
        'unit': {'module_type': 'TinyBlock', 'exclude': {'module_path': 'layers.3'}}, 'counts': [3, 2, 0], **flat,
    }})
    plans = policy(graph, _cfg(3))
    assert {p.stage_id for p in plans if p.op.get_module_fqn(TinyBlock) == 'layers.3'} == {2}


def test_repeated_calls_stay_on_one_rank(tmp_path):
    graph = _trace(tmp_path, loops=2)
    # layers.1 runs in stage 1 (rank 1) and stage 2 (rank 0) of a pipeline of two ranks.
    spec = {'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [[1, 1], [2, 1], [1, 0]]}}
    with pytest.raises(ValueError, match=r"different pipeline ranks .*\{'layers.1': \[0, 1\]\}"):
        from_yaml(spec)(graph, _cfg(2, pipeline_size=2))
    spec['pipeline']['colocate_repeated_calls'] = False
    plans = from_yaml(spec)(graph, _cfg(2, pipeline_size=2))
    assert {p.stage_id for p in plans} == set(range(6))


@pytest.mark.parametrize(('stages', 'pas_config', 'match'), [
    ([2, 2], {}, 'places 4 units, but pipeline.unit matched 6'),
    ([[2, 1], [2, 1]], {'pipeline_size': 3}, "pas_config\\['pipeline_size'\\] is 3"),
    # policies.fn would treat every stage as its own rank without pipeline_size.
    ([[2, 1], [2, 1]], {}, "pas_config\\['pipeline_size'\\] is None"),
    ([3, 3], {'pipeline_size': 0}, "must be a positive integer"),
    ([3, 3], {'pipeline_size': -1}, "must be a positive integer"),
])
def test_pipeline_stages_validation(tmp_path, stages, pas_config, match):
    graph = _trace(tmp_path, loops=2)
    policy = from_yaml({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': stages}})
    with pytest.raises(ValueError, match=match):
        policy(graph, _cfg(4, **pas_config))


def test_partition_rules_first_match_extends_and_when(tmp_path):
    (tmp_path / 'base.yaml').write_text("""
partition:
  default: replica
  rules:
    - {match: {param: "*.up.weight"}, partition: [1, 0]}
    - {match: {param: "*.down.weight"}, partition: [1, 1]}
""")
    child = {
        'extends': str(tmp_path / 'base.yaml'),
        'partition': {'rules': [
            # Child rules go first, so they win over the base rules.
            {'match': {'module_path': 'layers.0', 'param': '*.up.weight'}, 'partition': 'replica'},
            {'match': {'signature': '*relu'}, 'when': {'relu_auto': True}, 'partition': 'auto'},
        ]},
    }
    spec = load_spec(child)
    assert [r.get('partition') for r in spec['partition']['rules']] == ['replica', 'auto', [1, 0], [1, 1]]
    assert spec['partition']['default'] == 'replica'
    # Keys inside a section, e.g. a selector, are replaced rather than merged.
    assert load_spec({
        'extends': str(tmp_path / 'base.yaml'),
        'pipeline': {'unit': {'module_path': 'layers.*'}},
    })['pipeline'] == {'unit': {'module_path': 'layers.*'}}
    # An empty section keeps the base one.
    assert load_spec({'extends': str(tmp_path / 'base.yaml'), 'partition': None})['partition']['default'] == 'replica'
    (tmp_path / 'unit.yaml').write_text('pipeline: {unit: {module_type: TinyBlock}, counts: [4]}')
    assert load_spec({
        'extends': str(tmp_path / 'unit.yaml'), 'pipeline': {'unit': {'module_path': 'layers.*'}},
    })['pipeline'] == {'unit': {'module_path': 'layers.*'}, 'counts': [4]}

    graph = _trace(tmp_path)
    # A boolean condition treats a missing key as false.
    for relu_auto in (None, False, True):
        plans = from_yaml(child)(graph, _cfg(2) if relu_auto is None else _cfg(2, relu_auto=relu_auto))
        calls = _block_calls(plans)
        up = [p.partition for _, ps in calls for p in ps if p.op.name == 'linear'][::2]
        assert up == [None] + [OpPartition(input=1, dim=0)] * 3
        relu = [p.partition for _, ps in calls for p in ps if p.op.name == 'relu']
        assert relu == ['auto' if relu_auto else None] * 4

    off = {'partition': {'rules': [{'match': {'signature': '*relu'}, 'when': {'relu_auto': False}, 'partition': 'replica'}]}}
    assert _partitions(from_yaml(off)(graph, _cfg(2)), 'relu') == [None] * 4
    assert _partitions(from_yaml(off)(graph, _cfg(2, relu_auto=True)), 'relu') == ['auto'] * 4

    # {output, dim} splits along an output dim; negative dim is normalized to non-negative.
    by_output = {'partition': {'rules': [{'match': {'param': '*.up.weight'}, 'partition': {'output': 0, 'dim': -1}}]}}
    up = [p.partition for _, ps in _block_calls(from_yaml(by_output)(graph, _cfg(2))) for p in ps if p.op.name == 'linear'][::2]
    assert up == [OpPartition(input=2, dim=1)] * 4
    with pytest.raises(ValueError, match=r'partition.rules\[0\].partition: .* has no output 1'):
        from_yaml({'partition': {'rules': [{'match': {'param': '*.up.weight'}, 'partition': {'output': 1, 'dim': 0}}]}})(
            graph, _cfg(2))

    # One device: nothing is partitioned.
    assert all(p.partition is None for p in from_yaml(child)(graph, _cfg(1)))


def test_strict_rejects_rules_matching_nothing(tmp_path):
    graph = _trace(tmp_path)
    spec = {'partition': {'rules': [{'match': {'module_type': 'Missing'}, 'partition': 'replica'}]}}
    from_yaml(spec)(graph, _cfg(2))
    with pytest.raises(ValueError, match=r'cover no operator: \[.partition.rules\[0\].\]'):
        from_yaml({**spec, 'strict': True})(graph, _cfg(2))


def test_memory_groups_and_hooks(tmp_path):
    graph = _trace(tmp_path)
    ops = get_pas_ops(graph)

    def hook(*args):
        pass

    relus = [op for op in ops if op.name == 'relu']
    relus[1].pre_hook = hook
    relus[2].post_hook = hook
    relus[2].hook_meta = {'tag': 'keep'}

    plans = from_yaml({
        'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [3, 1]},
        'memory': {
            'rules': [
                {'match': {'module_path': 'layers.3'}, 'mode': 'none'},
                {'match': {'module_type': 'TinyBlock', 'stages': 0}, 'mode': 'recompute'},
                {'match': {'module_type': 'TinyBlock'}, 'mode': 'offload'},
            ],
        },
    })(graph, _cfg(2, pipeline_size=2))
    calls = [ps for _, ps in _block_calls(plans)]
    plan_of = {p.op: p for p in plans}

    # One recompute group per module call, also with hooked ops: the replay skips their hooks.
    assert [p.recompute_id for p in calls[0]] == [0] * 4
    assert [p.recompute_id for p in calls[1]] == [1] * 4
    assert [p.recompute_id for p in calls[2]] == [2] * 4
    assert plan_of[relus[1]].pre_hook is hook
    assert plan_of[relus[2]].post_hook is hook and plan_of[relus[2]].hook_meta == {'tag': 'keep'}
    # 'none' wins over later rules for the last call.
    assert all(p.recompute_id == -1 and p.offload_id == -1 for p in calls[3])
    assert all(p.offload_id == -1 for ps in calls for p in ps)
    for stages in (2, '2'):
        with pytest.raises(ValueError, match='out of range for 2 stages'):
            from_yaml({
                'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [3, 1]},
                'memory': {'rules': [{'match': {'module_type': 'TinyBlock', 'stages': stages}}]},
            })(graph, _cfg(2, pipeline_size=2))


def test_memory_recomputes_each_region_run(tmp_path):
    from tests.policies.test_selector import RegionModel
    inputs = {'x': torch.randn(2, 8, requires_grad=True)}
    with replace_all_device_with('cpu'):
        graph = to_ir_graph(to_fx_graph(RegionModel(), inputs), inputs, attr_savedir=tmp_path, constant_folding=False)
    plans = from_yaml({'memory': {'rules': [{'match': {'region': 'body'}}]}})(graph, _cfg(1))
    assert [p.recompute_id for p in plans] == [0, 0, 1, 1, -1]


def test_memory_groups_are_runs(tmp_path):
    graph = _trace(tmp_path)
    # Each run (here a module call) is one group, also for adjacent runs of one rule.
    plans = from_yaml({'memory': {'rules': [
        {'match': {'module_path': 'layers.[01]'}, 'mode': 'offload'},
        {'match': {'module_type': 'TinyBlock'}, 'mode': 'offload'},
    ]}})(graph, _cfg(1))
    assert [{p.offload_id for p in ps} for _, ps in _block_calls(plans)] == [{0}, {1}, {2}, {3}]

    # runs numbers the calls of each layer: 0 is the first loop of the looped layers.
    plans = from_yaml({'memory': {'rules': [{'match': {'module_type': 'TinyBlock', 'runs': 0}}]}})(
        _trace(tmp_path / 'loops', loops=2), _cfg(1))
    assert [(fqn, ps[0].recompute_id >= 0) for fqn, ps in _block_calls(plans)] == [
        ('layers.0', True), ('layers.1', True), ('layers.0', False), ('layers.1', False),
        ('layers.2', True), ('layers.3', True),
    ]

    # Runs in different stages are different groups as well.
    plans = from_yaml({
        'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [1, 3]},
        'memory': {'rules': [{'match': {'module_type': 'TinyBlock'}}]},
    })(graph, _cfg(2))
    assert [{p.recompute_id for p in ps} for _, ps in _block_calls(plans)] == [{0}, {1}, {2}, {3}]


@pytest.mark.parametrize(('spec', 'match'), [
    ({'tensor': {}}, 'Unknown keys in YAML policy'),
    ({'version': 2}, 'Unsupported YAML policy version'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock'}}}, "requires both 'unit' and 'counts'"),
    # pipeline.unit is a module selector.
    ({'pipeline': {'unit': {'module_type': 'TinyBlock', 'runs': 0}, 'counts': [1]}}, 'is a module selector and only takes'),
    ({'pipeline': {'unit': {'exclude': {'module_type': 'TinyBlock'}}, 'counts': [1]}}, 'pipeline.unit is a module selector and requires a non-empty'),
    ({'pipeline': {'unit': {'module_type': []}, 'counts': [2, 2]}}, 'pipeline.unit is a module selector and requires a non-empty'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock', 'exclude': {'signature': '*'}}, 'counts': [1]}}, 'pipeline.unit.exclude is a module selector'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [[1], [1, 2]]}}, 'equally long'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [4]}}, 'at least 2 stages'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [0, 0]}}, 'at least one unit'),
    ({'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [6, 0, 0]}}, 'only be 0 for the first or last stage'),
    ({'partition': {'default': 'tp'}}, 'partition.default must be'),
    ({'partition': {'rules': [{'match': {'module_type': 'TinyBlock'}}]}}, "requires 'partition'"),
    ({'partition': {'rules': [{'match': {}, 'partition': {'output': -1, 'dim': 0}}]}}, 'output must be non-negative'),
    ({'partition': {'rules': [{'module_type': 'TinyBlock', 'partition': 'replica'}]}}, 'Unknown keys'),
    ({'partition': {'rules': [{'partition': 'replica'}]}}, "requires 'match'"),
    ({'partition': {'rules': [{'match': {'module_type': 'TinyBlock'}, 'partition': [0]}]}}, r'partition.rules\[0\].partition must be'),
    ({'partition': {'rules': [{'match': {'module_type': 'TinyBlock'}, 'mode': 'recompute', 'partition': 'auto'}]}}, 'Unknown keys'),
    ({'partition': {'propagate': [{'seed': {}, 'input': -1, 'dim': 0}]}}, 'non-negative tensor index'),
    ({'partition': {'propagate': [{'name': '', 'seed': {}, 'input': 0, 'dim': 0}]}}, 'name must be a non-empty string'),
    ({'partition': {'propagate': [{'name': 'seq', 'seed': {}, 'input': 0, 'dim': 0}] * 2}}, "'seq' is already used"),
    ({'memory': {'rules': [{'match': {'module_type': 'TinyBlock'}, 'mode': 'swap'}]}}, r'memory.rules\[0\].mode must be'),
    # Memory rules select whole module calls or region runs.
    ({'memory': {'rules': [{'match': {'module_type': 'TinyBlock', 'signature': '*'}}]}}, 'is a region selector and only takes'),
    ({'memory': {'rules': [{'match': {'stages': 0}}]}}, 'is a region selector and requires a non-empty'),
    ({'memory': {'rules': [{'match': {'region': None}}]}}, 'is a region selector and requires a non-empty'),
    ({'partition': {'rules': [{'match': {'module_type': [], 'runs': 0}, 'partition': 'replica'}]}}, 'runs counts the runs'),
])
def test_schema_validation(spec, match):
    with pytest.raises(ValueError, match=match):
        from_yaml(spec)


def test_extends_cycle_and_missing_files(tmp_path):
    (tmp_path / 'a.yaml').write_text('extends: b.yaml\n')
    (tmp_path / 'b.yaml').write_text('extends: a.yaml\n')
    with pytest.raises(ValueError, match='Cyclic YAML policy extends'):
        load_spec(tmp_path / 'a.yaml')
    with pytest.raises(FileNotFoundError, match='missing.yaml'):
        load_spec({'extends': str(tmp_path / 'missing.yaml')})
    with pytest.raises(FileNotFoundError, match='typo.yaml'):
        from_yaml(str(tmp_path / 'typo.yaml'))


def test_extends_later_bases_take_precedence(tmp_path):
    (tmp_path / 'a.yaml').write_text(
        'partition: {default: replica, rules: [{match: {module_type: A}, partition: replica}], '
        'propagate: [{name: a_dim, seed: {module_type: A}, input: 0, dim: 0}]}'
    )
    (tmp_path / 'b.yaml').write_text(
        'partition: {default: auto, rules: [{match: {module_type: B}, partition: auto}], '
        'propagate: [{name: b_dim, seed: {module_type: B}, input: 0, dim: 0}]}'
    )
    spec = load_spec({'extends': [str(tmp_path / 'a.yaml'), str(tmp_path / 'b.yaml')]})
    assert spec['partition']['default'] == 'auto'
    assert [r['match']['module_type'] for r in spec['partition']['rules']] == ['B', 'A']
    assert [p['name'] for p in spec['partition']['propagate']] == ['b_dim', 'a_dim']


def _partitions(plans, name):
    return [p.partition for p in plans if p.op.name == name]


def test_propagated_dim_covers_every_op_with_it(tmp_path):
    graph = _trace(tmp_path)
    plans = from_yaml({'partition': {'propagate': [BATCH]}})(graph, _cfg(2))
    # The batch dim of the input reaches every op through the annotations,
    # including the preamble, the head and the reduction of the loss.
    assert all(p.partition == OpPartition(input=0, dim=0) for p in plans)

    # One seed on the intermediate dim of a bias-free MLP splits it Megatron style,
    # seeded by the weight or by an output of an op that has the dim.
    for seed in ({'seed': {'param': '*.up.weight'}, 'input': 1, 'dim': 0},
                 # The output dim of up is the intermediate dim; its input dim -1 is the hidden dim.
                 {'seed': {'param': '*.up.weight'}, 'output': 0, 'dim': -1}):
        plans = from_yaml({'partition': {'default': 'replica', 'propagate': [seed]}})(graph, _cfg(2))
        assert _partitions(plans, 'linear')[:2] == [OpPartition(input=1, dim=0), OpPartition(input=0, dim=1)]
        assert _partitions(plans, 'relu') == [OpPartition(input=0, dim=1)] * 4
        assert _partitions(plans, 'mul') == [None]

    # A linear with a bias annotates its input dim as not splittable, so a biased down is not split.
    plans = from_yaml({'partition': {'default': 'replica', 'propagate': [
        {'seed': {'param': '*.up.weight'}, 'input': 1, 'dim': 0},
    ]}})(_trace(tmp_path / 'bias', bias=True), _cfg(2))
    assert _partitions(plans, 'linear')[:2] == [OpPartition(input=1, dim=0), None]


def test_propagations_rules_and_order(tmp_path, caplog):
    graph = _trace(tmp_path)
    mlp = {'name': 'mlp', 'seed': {'param': '*.up.weight'}, 'input': 1, 'dim': 0}
    spec = {'explain': True, 'partition': {
        'propagate': [mlp, BATCH],
        'rules': [
            {'match': {'module_path': 'layers.0'}, 'partition': 'auto'},  # exempt from propagate
            {'match': {'module_type': 'TinyBlock', 'signature': '*add'}, 'partition': 'replica'},
        ],
    }}
    with caplog.at_level('INFO', logger='nnscaler.policies.yaml.policy'):
        plans = from_yaml(spec)(graph, _cfg(2))
    calls = [ps for _, ps in _block_calls(plans)]
    assert all(p.partition == 'auto' for p in calls[0])
    # The first propagate entry wins where an op has both dims.
    assert [p.partition for p in calls[1]] == [
        OpPartition(input=1, dim=0), OpPartition(input=0, dim=1), OpPartition(input=0, dim=1), None,
    ]
    # Entries are labeled as `partition.propagate[i](name)` when named, else `partition.propagate[i]`.
    assert '    partition.propagate[0](mlp): 9\n    partition.propagate[1]: 4' in caplog.text
    assert '  dims per propagation seed:\n    partition.propagate[0](mlp): 4\n    partition.propagate[1]: 1' in caplog.text
    # Ops handled by explicit rules (layers.0 and residual adds) are intentional overrides, not unsplit gaps.
    assert 'not split despite a propagated dim: none' in caplog.text

    with pytest.raises(ValueError, match=r'partition.propagate\[0\].seed selects no operator'):
        from_yaml({'partition': {'propagate': [{**BATCH, 'seed': {'module_type': 'Missing'}}]}})(graph, _cfg(2))
    with pytest.raises(ValueError, match="requires 'seed', 'dim' and exactly one of 'input' or 'output'"):
        from_yaml({'partition': {'propagate': [{'seed': {'module_type': 'TinyBlock'}, 'input': 0, 'output': 0, 'dim': 0}]}})


def test_predefined_yaml_policy_requires_pas_config(tmp_path):
    from nnscaler.policies import pas_yaml
    with pytest.raises(ValueError, match="requires pas_config\\['spec'\\]"):
        pas_yaml(_trace(tmp_path), _cfg(1))


def test_explain_logs_plan_summary(tmp_path, caplog):
    graph = _trace(tmp_path)
    with caplog.at_level('INFO', logger='nnscaler.policies.yaml.policy'):
        from_yaml({
            'pipeline': {'unit': {'module_type': 'TinyBlock'}, 'counts': [2, 2]},
            'partition': {'rules': MEGATRON_RULES},
            'memory': {'rules': [{'match': {'module_type': 'TinyBlock', 'stages': -1}}]},
        }, explain=True)(graph, _cfg(4, pipeline_size=2))
    assert '2 stages, pipeline size 2, tensor parallel size 2' in caplog.text
    assert '    partition.rules[0]: 4' in caplog.text and '    memory.rules[0]: 8' in caplog.text
    assert 'not split despite a propagated dim: none' in caplog.text
    assert 'recompute: 2 groups (8 ops)' in caplog.text


class _LinearLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.ln = nn.LayerNorm(8)

    def forward(self, x):
        return self.ln(self.proj(x)).sum()


@replace_all_device_with('cpu')
def test_auto_partition_falls_back_to_replica_on_unsplittable_dim(tmp_path):
    """LayerNorm cannot be split along the propagated hidden dim, so `propagate` leaves it to `default: auto`,
    which falls back to replica instead of raising."""
    spec = {
        'partition': {
            'default': 'auto',
            'propagate': [
                {'name': 'h', 'seed': {'param': '*proj.weight'}, 'input': 1, 'dim': 0},
            ],
        },
    }
    parallelize(
        _LinearLayerNorm(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        from_yaml(spec),
        ComputeConfig(2, 2),
        gen_savedir=tmp_path / 'auto_ok',
        load_module=False,
    )

    # An explicit partition on the frozen dim still raises RuntimeError.
    bad_spec = {
        'partition': {
            'default': 'replica',
            'rules': [{'match': {'signature': '*layer_norm'}, 'partition': [0, 1]}],
        },
    }
    with pytest.raises(RuntimeError):
        parallelize(
            _LinearLayerNorm(),
            {'x': torch.randn(4, 8, requires_grad=True)},
            from_yaml(bad_spec),
            ComputeConfig(2, 2),
            gen_savedir=tmp_path / 'explicit_fail',
            load_module=False,
        )


class _SingleOpRegionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        import nnscaler
        with nnscaler.region('single'):
            y = self.proj(x)
        return y.sum()


@replace_all_device_with('cpu')
def test_singleton_recompute_region_emits_checkpoint(tmp_path):
    """A single-operator recompute region still emits a checkpoint wrapper."""
    spec = {'memory': {'rules': [{'match': {'region': 'single'}, 'mode': 'recompute'}]}}
    parallelize(
        _SingleOpRegionModel(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        from_yaml(spec),
        ComputeConfig(1, 1),
        gen_savedir=tmp_path / 'single_rc',
        load_module=False,
    )
    code = first((tmp_path / 'single_rc').rglob('gencode0.py')).read_text()
    assert code.count('nnscaler.runtime.function.checkpoint(') == 1


def _yaml_test_pre_hook(module, meta, inputs, kwargs):
    pass


def _yaml_test_post_hook(module, meta, inputs, kwargs, output):
    pass


@replace_all_device_with('cpu')
def test_propagate_match_restricts_scope(tmp_path):
    """propagate.match (a region selector) limits splitting to the matched module calls or regions."""
    graph = _trace(tmp_path)
    # Seed is on layers.0, but match restricts propagation to layers.2 and layers.3 only.
    spec = {
        'partition': {
            'default': 'replica',
            'propagate': [{
                'name': 'batch_tail',
                'seed': {'module_path': 'layers.0', 'signature': '*linear'},
                'input': 0,
                'dim': 0,
                'match': {'module_path': 'layers.[23]'},
            }],
        },
    }
    plans = from_yaml(spec)(graph, _cfg(2))
    calls = _block_calls(plans)
    assert all(p.partition is None for _, ps in calls[:2] for p in ps)
    assert all(p.partition == OpPartition(input=0, dim=0) for _, ps in calls[2:] for p in ps)

    # Non-region selector keys (e.g. signature) in propagate.match are rejected.
    with pytest.raises(ValueError, match=r'partition\.propagate\[0\]\.match is a region selector'):
        from_yaml({'partition': {'propagate': [{**BATCH, 'match': {'module_type': 'TinyBlock', 'signature': '*linear'}}]}})


@replace_all_device_with('cpu')
def test_hook_section_rules_override_and_codegen(tmp_path, caplog):
    """hook.rules replaces (pre, post, meta) as a whole, warns on overriding existing hooks, and emits call_hook."""
    graph = _trace(tmp_path)
    ops = get_pas_ops(graph)

    def existing_pre(*args):
        pass

    relus = [op for op in ops if op.name == 'relu']
    relus[0].pre_hook = existing_pre
    relus[1].post_hook = existing_pre
    relus[3].pre_hook = existing_pre

    post_path = f'{__name__}._yaml_test_post_hook'
    pre_path = f'{__name__}._yaml_test_pre_hook'
    with caplog.at_level('WARNING', logger='nnscaler.policies.yaml.policy'):
        plans = from_yaml({
            'hook': {
                'rules': [
                    # Replaces existing_pre as a whole (pre defaults to None) and logs a warning.
                    {'match': {'module_path': 'layers.0', 'signature': '*relu'}, 'post': post_path, 'meta': {'layer': 0}},
                    # Explicitly clear existing post_hook with null.
                    {'match': {'module_path': 'layers.1', 'signature': '*relu'}, 'post': None},
                    # Conditional hook gated by when.
                    {'match': {'module_path': 'layers.2', 'signature': '*relu'}, 'pre': pre_path, 'when': {'enable_pre': True}},
                ],
            },
        })(graph, _cfg(1, enable_pre=True))
    plan_of = {p.op: p for p in plans}

    assert 'hook.rules[0] overrides existing hook configuration' in caplog.text
    assert 'hook.rules[1] overrides existing hook configuration' in caplog.text
    assert plan_of[relus[0]].pre_hook is None
    assert plan_of[relus[0]].post_hook is _yaml_test_post_hook
    assert plan_of[relus[0]].hook_meta == {'layer': 0}

    assert plan_of[relus[1]].pre_hook is None and plan_of[relus[1]].post_hook is None
    assert plan_of[relus[2]].pre_hook is _yaml_test_pre_hook
    # Unmatched op preserves its pre-existing hook.
    assert plan_of[relus[3]].pre_hook is existing_pre and plan_of[relus[3]].post_hook is None

    # Schema validation for hook rules.
    with pytest.raises(ValueError, match="requires at least one of 'pre' or 'post'"):
        from_yaml({'hook': {'rules': [{'match': {'signature': '*relu'}, 'meta': 1}]}})
    with pytest.raises(ValueError, match='cannot import hook'):
        from_yaml({'hook': {'rules': [{'match': {'signature': '*relu'}, 'post': 'no_such_mod.fn'}]}})
    # Non-module-level callables (lambda, local function, class method) are rejected up front.
    for bad_hook in (lambda *a: None, existing_pre, TinyBlock.forward):
        with pytest.raises(ValueError, match='must be a module-level function'):
            from_yaml({'hook': {'rules': [{'match': {'signature': '*relu'}, 'post': bad_hook}]}})

    # End-to-end codegen emits call_hook for YAML-configured hooks.
    parallelize(
        _SingleOpRegionModel(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        from_yaml({'hook': {'rules': [
            {'match': {'region': 'single'}, 'pre': pre_path, 'post': post_path, 'meta': 'm'},
        ]}}),
        ComputeConfig(1, 1),
        gen_savedir=tmp_path / 'hook_gen',
        load_module=False,
    )
    code = first((tmp_path / 'hook_gen').rglob('gencode0.py')).read_text()
    assert f'call_hook({__name__}._yaml_test_pre_hook, self, \'m\'' in code
    assert f'call_hook({__name__}._yaml_test_post_hook, self, \'m\'' in code


class _TwoLayerRegionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj1 = nn.Linear(8, 8, bias=False)
        self.proj2 = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        import nnscaler
        h = self.proj1(x)
        with nnscaler.region('single'):
            y = self.proj2(h)
        return y.sum()


@replace_all_device_with('cpu')
def test_fn_dict_and_mixed_module_yaml_cache_invalidation(tmp_path):
    """policies.fn accepts a dict directly, and MixedModule expands pas_config['spec'] so YAML edits invalidate reuse."""
    from nnscaler.cli.mixed_module import ModuleParallelizeConfigAdapter
    from nnscaler.cli.trainer_args import TrainerArgs
    from nnscaler.policies import fn

    # 1. policies.fn directly accepts a dict spec and applies its memory rules.
    graph = _trace(tmp_path / 'fn_ir', nlayers=2)
    dist_graph = fn(graph, ComputeConfig(1, 1), {'memory': {'rules': [{'match': {'module_type': 'TinyBlock'}, 'mode': 'offload'}]}})
    assert any(n.offload is not None for n in get_pas_ops(dist_graph))

    # 2. MixedModule.resolve_compute_config expands spec + extends into a plain dict,
    #    so editing a base YAML file invalidates reuse='match' and triggers regeneration on reuse='moo'.
    cfg_dir = tmp_path / 'exp'
    cfg_dir.mkdir()
    base_file = cfg_dir / 'base.yaml'
    child_file = cfg_dir / 'child.yaml'
    base_file.write_text('memory:\n  rules: []\n', encoding='utf-8')
    child_file.write_text('extends: base.yaml\n', encoding='utf-8')

    trainer_yaml = cfg_dir / 'train.yaml'
    trainer_yaml.write_text(
        f"""
model:
  type: tests.policies.test_yaml_policy._TwoLayerRegionModel
optimizer:
  type: torch.optim.SGD
  args: {{lr: 0.01}}
dataset:
  type: torch.utils.data.TensorDataset
pas_policy: yaml
gen_savedir: {tmp_path / 'file_gen'}
gen_reuse: moo
max_epochs: 1
compute_config:
  plan_ngpus: 1
  runtime_ngpus: 1
  use_end2end: true
  pas_config:
    spec: {child_file}
""",
        encoding='utf-8',
    )
    ta = TrainerArgs.from_yaml(str(trainer_yaml))
    mm = ModuleParallelizeConfigAdapter(ta)
    resolved_cc_1 = mm.resolve_compute_config()
    assert resolved_cc_1.pas_config['spec'] == {'memory': {'rules': []}}
    # Caller's original compute_config keeps the file path string unchanged.
    assert ta.compute_config.pas_config['spec'] == str(child_file)

    gen_dir = tmp_path / 'file_gen'
    parallelize(
        _TwoLayerRegionModel(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        mm.resolved_pas_policy,
        resolved_cc_1,
        gen_savedir=gen_dir,
        reuse='moo',
        load_module=False,
    )
    assert 'nnscaler.runtime.function.checkpoint(' not in first(gen_dir.rglob('gencode0.py')).read_text()

    # Edit the extended base file: resolve_compute_config reflects the change and invalidates reuse.
    base_file.write_text(
        'memory:\n  rules:\n    - {match: {region: single}, mode: recompute}\n',
        encoding='utf-8',
    )
    resolved_cc_2 = mm.resolve_compute_config()
    assert resolved_cc_2.pas_config['spec'] == {
        'memory': {'rules': [{'match': {'region': 'single'}, 'mode': 'recompute'}]},
    }
    with pytest.raises(RuntimeError, match='Code generation failed') as exc_info:
        parallelize(
            _TwoLayerRegionModel(),
            {'x': torch.randn(4, 8, requires_grad=True)},
            mm.resolved_pas_policy,
            resolved_cc_2,
            gen_savedir=gen_dir,
            reuse='match',
            load_module=False,
        )
    assert 'do not match with current config' in str(exc_info.value.__cause__)
    parallelize(
        _TwoLayerRegionModel(),
        {'x': torch.randn(4, 8, requires_grad=True)},
        mm.resolved_pas_policy,
        resolved_cc_2,
        gen_savedir=gen_dir,
        reuse='moo',
        load_module=False,
    )
    assert first(gen_dir.rglob('gencode0.py')).read_text().count(
        'nnscaler.runtime.function.checkpoint('
    ) == 1


def test_cli_trainer_args_yaml_policy_path_and_inline_dict(tmp_path):
    """TrainerArgs.from_yaml accepts a YAML path or an inline dict in pas_config['spec']."""
    from nnscaler.cli.trainer_args import TrainerArgs

    cfg_dir = tmp_path / 'exp'
    cfg_dir.mkdir()
    policy_file = cfg_dir / 'my_policy.yaml'
    policy_file.write_text('memory:\n  rules:\n    - {match: {module_type: TinyBlock}}\n', encoding='utf-8')

    # Case 1: file path in pas_config.spec.
    trainer_yaml = cfg_dir / 'train.yaml'
    trainer_yaml.write_text(
        f"""
model:
  type: tests.policies.test_yaml_policy._SingleOpRegionModel
optimizer:
  type: torch.optim.SGD
  args: {{lr: 0.01}}
dataset:
  type: torch.utils.data.TensorDataset
pas_policy: yaml
max_epochs: 1
compute_config:
  plan_ngpus: 1
  runtime_ngpus: 1
  use_end2end: true
  pas_config:
    spec: {policy_file}
""",
        encoding='utf-8',
    )
    ta = TrainerArgs.from_yaml(str(trainer_yaml))
    assert ta.resolved_pas_policy == 'yaml'
    assert ta.compute_config.pas_config['spec'] == str(policy_file)

    # Case 2: inline dict in pas_config.spec.
    inline_yaml = cfg_dir / 'train_inline.yaml'
    inline_yaml.write_text(
        """
model:
  type: tests.policies.test_yaml_policy._SingleOpRegionModel
optimizer:
  type: torch.optim.SGD
  args: {lr: 0.01}
dataset:
  type: torch.utils.data.TensorDataset
pas_policy: yaml
max_epochs: 1
compute_config:
  plan_ngpus: 1
  runtime_ngpus: 1
  use_end2end: true
  pas_config:
    spec:
      memory:
        rules:
          - {match: {region: single}, mode: recompute}
""",
        encoding='utf-8',
    )
    ta_inline = TrainerArgs.from_yaml(str(inline_yaml))
    assert ta_inline.resolved_pas_policy == 'yaml'
    assert isinstance(ta_inline.compute_config.pas_config['spec'], dict)

    # Case 3: direct .yaml file path in pas_policy (resolved to 'yaml' + expanded spec in MixedModule).
    from nnscaler.cli.mixed_module import ModuleParallelizeConfigAdapter

    direct_yaml = cfg_dir / 'train_direct.yaml'
    direct_yaml.write_text(
        f"""
model:
  type: tests.policies.test_yaml_policy._SingleOpRegionModel
optimizer:
  type: torch.optim.SGD
  args: {{lr: 0.01}}
dataset:
  type: torch.utils.data.TensorDataset
pas_policy: {policy_file}
max_epochs: 1
compute_config:
  plan_ngpus: 1
  runtime_ngpus: 1
  use_end2end: true
""",
        encoding='utf-8',
    )
    ta_direct = TrainerArgs.from_yaml(str(direct_yaml))
    assert ta_direct.resolved_pas_policy == 'yaml'
    cc = ModuleParallelizeConfigAdapter(ta_direct).resolve_compute_config()
    assert cc.pas_config['__pas_name'] == 'yaml'
    assert cc.pas_config['spec'] == {'memory': {'rules': [{'match': {'module_type': 'TinyBlock'}}]}}

    # Specifying both a YAML pas_policy file and pas_config['spec'] raises ValueError.
    ta_direct.compute_config.pas_config['spec'] = str(policy_file)
    with pytest.raises(ValueError, match="Cannot specify both"):
        ModuleParallelizeConfigAdapter(ta_direct).resolve_compute_config()

    # Case 4: parallelize() directly accepts a .yaml path (str or Path).
    single_policy = cfg_dir / 'single.yaml'
    single_policy.write_text('memory:\n  rules:\n    - {match: {region: single}, mode: recompute}\n', encoding='utf-8')
    with replace_all_device_with('cpu'):
        parallelize(
            _SingleOpRegionModel(),
            {'x': torch.randn(4, 8, requires_grad=True)},
            single_policy,
            ComputeConfig(1, 1),
            gen_savedir=tmp_path / 'direct_path_gen',
            load_module=False,
        )
    assert first((tmp_path / 'direct_path_gen').rglob('gencode0.py')).read_text().count(
        'nnscaler.runtime.function.checkpoint('
    ) == 1



