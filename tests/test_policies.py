#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import re
import tempfile
from typing import *

import pytest
import torch
import torch.nn as nn

from nnscaler.parallel import ComputeConfig, _load_parallel_module_class, parallelize
from nnscaler.policies import get_called_self_module_name, get_pas_ops
from nnscaler.graph.graph import IRGraph, IRSegment
from nnscaler.graph.schedule.schedplan import ScheduleAction, SchedulePlan, StreamConfig, StreamContext
from tests.launch_torchrun import launch_torchrun
from tests.parallel_module.common import FFN, init_distributed
from tests.parallel_module.test_gencode import _gencode_contains, print_gencode

from .utils import init_random, raises_with_cause, replace_all_device_with

MBS = 2
DIM = 16
LAYERS = 16


class RecomputeTarget(nn.Module):
    pass


class ReusedRecomputeBlock(nn.Module):
    def forward(self, x):
        return x.sin().cos()


class ReusedRecomputeModel(nn.Module):
    def __init__(self, direct_forward=False):
        super().__init__()
        self.block = ReusedRecomputeBlock()
        self.direct_forward = direct_forward

    def forward(self, x):
        for _ in range(2):
            x = self.block.forward(x) if self.direct_forward else self.block(x)
        return x.sum()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('direct_forward', [False, True])
def test_apply_module_recompute_separates_adjacent_reused_module_calls(tmp_path, direct_forward):
    from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
    from nnscaler.policies import apply_module_recompute

    inputs = {'x': torch.randn(2, 4, requires_grad=True)}
    traced = to_fx_graph(ReusedRecomputeModel(direct_forward), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    graph.backward(graph.output(0))
    result = apply_module_recompute(graph, ReusedRecomputeBlock)

    assert [len(group) for group in result.planned_groups] == [2, 2]
    assert result.applied_group_count == 2


class InnerRecomputeModule(nn.Module):
    def forward(self, x):
        return x.cos()


class OuterRecomputeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = InnerRecomputeModule()

    def forward(self, x):
        return self.inner(x.sin()).tanh()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('inner_first', [True, False])
def test_apply_module_recompute_keeps_nested_matches_in_outer_call(tmp_path, inner_first):
    from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
    from nnscaler.policies import apply_module_recompute, group_nodes_by_modules

    model = ReusedRecomputeModel()
    model.block = OuterRecomputeBlock()
    inputs = {'x': torch.randn(2, 4, requires_grad=True)}
    traced = to_fx_graph(model, inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    graph.backward(graph.output(0))
    types = [InnerRecomputeModule, OuterRecomputeBlock]
    if not inner_first:
        types.reverse()
    expected = group_nodes_by_modules(graph, types)
    result = apply_module_recompute(graph, types)

    assert [len(group) for group in expected] == [3, 3]
    assert result.planned_groups == tuple(tuple(group) for group in expected)
    assert result.applied_group_count == 2
    assert result.applied_op_count == 6


class OneOpRecomputeBlock(nn.Module):
    def forward(self, x):
        return torch.tanh(x)


class OneOpRecomputeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.block = OneOpRecomputeBlock()

    def forward(self, x):
        return self.block(self.fc(x)).sum()


@replace_all_device_with('cpu')
def test_apply_module_recompute_keeps_single_operator_module(tmp_path):
    import ast
    from nnscaler.policies import OpPlan, apply_module_recompute

    def policy(graph, cfg):
        plans = [OpPlan(op) for op in get_pas_ops(graph)]
        result = apply_module_recompute(graph, OneOpRecomputeBlock, op_plans=plans)
        # A selected module that traces to one operator is still recomputed.
        assert (result.planned_group_count, result.planned_op_count, result.applied_op_count) == (1, 1, 1)
        return plans

    parallelize(
        OneOpRecomputeModel(), {'x': torch.randn(2, 4)}, policy,
        ComputeConfig(1, 1), gen_savedir=tmp_path, load_module=False,
    )
    generated = next(tmp_path.rglob('gencode0.py')).read_text()
    recomputes = [node for node in ast.walk(ast.parse(generated))
                  if isinstance(node, ast.FunctionDef) and node.name.startswith('recompute')]
    assert len(recomputes) == 1 and 'tanh' in ast.unparse(recomputes[0])


class HookRecomputeBlock(nn.Module):
    def forward(self, x):
        return x.sin().cos().tanh().sin().cos()


class HookRecomputeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = HookRecomputeBlock()

    def forward(self, x):
        return self.block(x).sum()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('hook_kind', ['pre_hook', 'post_hook'])
@pytest.mark.parametrize('pass_plans', [False, True])
def test_apply_module_recompute_excludes_planned_hooks_from_codegen(tmp_path, hook_kind, pass_plans):
    import ast
    from nnscaler.policies import OpPlan, apply_module_recompute

    def policy(graph, cfg):
        plans = [OpPlan(op) for op in get_pas_ops(graph)]
        hooked = next(plan for plan in plans if plan.op.fn == torch.tanh)
        setattr(hooked, hook_kind, hello)
        result = apply_module_recompute(
            graph, HookRecomputeBlock, op_plans=plans if pass_plans else None,
        )
        if pass_plans:
            assert result.skipped_hook_ops == 1
            assert result.planned_group_count == 2
            assert hooked.op.recompute is None
        return plans

    if not pass_plans:
        with pytest.raises(RuntimeError, match='Code generation failed') as exc:
            parallelize(
                HookRecomputeModel(), {'x': torch.randn(2, 4, requires_grad=True)}, policy,
                ComputeConfig(1, 1), gen_savedir=tmp_path, load_module=False,
            )
        assert isinstance(exc.value.__cause__, ValueError)
        assert 'pass op_plans' in str(exc.value.__cause__)
        return

    parallelize(
        HookRecomputeModel(), {'x': torch.randn(2, 4, requires_grad=True)}, policy,
        ComputeConfig(1, 1), gen_savedir=tmp_path, load_module=False,
    )
    generated = next(tmp_path.rglob('gencode0.py')).read_text()
    recomputes = [node for node in ast.walk(ast.parse(generated))
                  if isinstance(node, ast.FunctionDef) and node.name.startswith('recompute')]
    assert len(recomputes) == 2
    assert all('tests.test_policies.hello' not in ast.unparse(node) for node in recomputes)
    assert generated.count('call_hook(tests.test_policies.hello,') == 1


@replace_all_device_with('cpu')
@pytest.mark.parametrize('direct_forward', [False, True])
def test_group_nodes_by_modules_separates_adjacent_reused_module_calls(tmp_path, direct_forward):
    from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph
    from nnscaler.policies import group_nodes_by_modules

    inputs = {'x': torch.randn(2, 4, requires_grad=True)}
    traced = to_fx_graph(ReusedRecomputeModel(direct_forward), inputs)
    graph = to_ir_graph(traced, inputs, attr_savedir=tmp_path, constant_folding=False)
    groups = group_nodes_by_modules(graph, ReusedRecomputeBlock)

    assert [[node.name for node in group] for group in groups] == [['sin', 'cos'], ['sin', 'cos']]


@replace_all_device_with('cpu')
@pytest.mark.parametrize('memory_mode', ['recompute', 'offload'])
def test_group_nodes_by_modules_in_fn_policy(tmp_path, memory_mode):
    import ast
    from nnscaler.policies import OpPlan, group_nodes_by_modules

    def policy(graph, cfg):
        plans = {op: OpPlan(op) for op in get_pas_ops(graph)}
        for group_id, group in enumerate(group_nodes_by_modules(graph, ReusedRecomputeBlock)):
            for node in group:
                setattr(plans[node], f'{memory_mode}_id', group_id)
        return plans.values()

    parallelize(
        ReusedRecomputeModel(), {'x': torch.randn(2, 4, requires_grad=True)}, policy,
        ComputeConfig(1, 1), gen_savedir=tmp_path, load_module=False,
    )
    generated = next(tmp_path.rglob('gencode0.py')).read_text()
    if memory_mode == 'recompute':
        recomputes = [node for node in ast.walk(ast.parse(generated))
                      if isinstance(node, ast.FunctionDef) and node.name.startswith('recompute')]
        assert len(recomputes) == 2
    else:
        assert generated.count('with self.cpu_offloading_hooks():') == 2


class _FakeGroupNode:
    def __init__(self, *stack):
        # stack: (fqn, module type) pairs, outermost first
        self.module_stack = dict(stack)
        self.module_call_stack = None  # graph traced without invocation ids


class _FakeGroupGraph:
    def __init__(self, nodes):
        self.nodes = nodes

    def select(self, ntype=None):
        return self.nodes


class GroupInnerTarget(nn.Module):
    pass


def test_group_nodes_by_modules_group_boundaries():
    from nnscaler.policies import group_nodes_by_modules

    block0, block1 = ("blocks.0", RecomputeTarget), ("blocks.1", RecomputeTarget)
    inner = ("blocks.1.inner", GroupInnerTarget)
    nodes = [
        _FakeGroupNode(),
        _FakeGroupNode(block0),
        _FakeGroupNode(block0),
        _FakeGroupNode(),                    # ends the group
        _FakeGroupNode(block0),
        _FakeGroupNode(block1),              # FQN change
        _FakeGroupNode(block1, inner),       # nested match stays in the outer call
        _FakeGroupNode(block1),
        _FakeGroupNode(inner),               # only the inner type matches
    ]
    groups = group_nodes_by_modules(_FakeGroupGraph(nodes), [GroupInnerTarget, RecomputeTarget])

    assert groups == [nodes[1:3], nodes[4:5], nodes[5:8], nodes[8:9]]


class MLP(nn.Module):
    def __init__(self, dim: int = DIM, nlayers: int = LAYERS):
        init_random()
        super().__init__()
        self.layers = torch.nn.ModuleList([])
        for _ in range(nlayers):
            self.layers.append(nn.Linear(dim, dim, bias=False))
        self.loss_fn = nn.BCELoss()

    def forward(self, data: Dict[str, torch.Tensor]):
        x = data['data']
        for layer in self.layers:
            x = layer(x)
        x = torch.sigmoid(x)
        loss = self.loss_fn(x, data['target'])
        return loss


def dummy_data(device=None):
    kwargs = {'device': device} if device is not None else {}
    return {
        'data': torch.randn(MBS, DIM, **kwargs),
        'target': torch.rand(MBS, DIM, **kwargs),
    }


@replace_all_device_with('cpu')
def test_autodist():
    with tempfile.TemporaryDirectory() as tempdir:
        m_new = parallelize(
            MLP(),
            {'data': dummy_data()},
            'autodist',
            ComputeConfig(2, 4, pas_config={
                    'update_freq': 1,
                    'task_name': 'test_autodist',
                    'parallel_profile': False,
                    'mem_constraint': 1,
            }),
            gen_savedir=tempdir,
            load_module=False
        )
        assert m_new is None


@replace_all_device_with('cpu')
def test_autodist_reuse_does_not_mutate_compute_config():
    with tempfile.TemporaryDirectory() as tempdir:
        compute_config = ComputeConfig(
            1,
            1,
            use_end2end=True,
            pas_config={
                'update_freq': 1,
                'parallel_profile': False,
                'legacy': False,
                'mem_constraint': 1,
            },
        )
        expected_pas_config = compute_config.pas_config.copy()

        for _ in range(2):
            parallelize(
                MLP(),
                {'data': dummy_data()},
                'autodist',
                compute_config,
                gen_savedir=tempdir,
                reuse='match',
                load_module=False,
            )
            assert compute_config.pas_config == expected_pas_config


def test_call_name():
    assert get_called_self_module_name('self.up_proj(x)') == 'up_proj'
    assert get_called_self_module_name('self.act_fn(self.gate_proj(x))') == 'act_fn'
    assert get_called_self_module_name('self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))') == 'down_proj'
    assert get_called_self_module_name('torch.tanh(x)') == ''
    assert get_called_self_module_name('x * y') == ''
    assert get_called_self_module_name('self.up_proj(x).transpose()') == ''


def test_op_plan_rejects_recompute_with_cpu_offload():
    from nnscaler.ir.operator import IRFwOperation
    from nnscaler.policies import OpPlan

    node = IRFwOperation('test', 'test', inputs=[], num_outputs=0)
    with pytest.raises(ValueError, match='recompute_id and offload_id cannot both be set'):
        OpPlan(node, recompute_id=0, offload_id=0)


class FnPolicyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = FFN(4, 8)

    def forward(self, x):
        x = x * 2
        x =  self.ffn(x)
        x = x + 3
        return x


def invalid_combined_memory_graph_policy(graph, cfg):
    nodes = get_pas_ops(graph)
    graph.offload(nodes)
    graph.recompute(nodes)
    return graph


@replace_all_device_with('cpu')
def test_graph_policy_rejects_recompute_with_cpu_offload(tmp_path):
    with raises_with_cause(ValueError, match='cannot be applied'):
        parallelize(
            FnPolicyModule(),
            {'x': torch.randn(2, 4)},
            invalid_combined_memory_graph_policy,
            ComputeConfig(1, 1),
            gen_savedir=tmp_path,
            load_module=False,
        )


def megatron_ffn_policy(graph, cfg):
    from nnscaler.ir import IRSubTensor
    from nnscaler.policies import OpPlan, OpPartition

    for node in get_pas_ops(graph):
        if FFN not in node.module_class_chain: # work on FFN module
            continue

        if node.fn in [torch.tanh, torch.mul]:
            yield OpPlan(node, partition=OpPartition(input=0, dim=1))
            continue

        assert node.fn == torch.nn.functional.linear

        input1: IRSubTensor = node.input(1)
        if not input1.is_param():  # linear weight param
            continue

        # we will partition gate_proj/up_proj with column parallelism (tp=ngpus)
        # and partition down_proj with row parallelism (tp=ngpus)

        if input1.name.endswith('gate_proj.weight') or input1.name.endswith('up_proj.weight'):
            # gate_proj/up_proj
            # column parallelism
            yield OpPlan(node, partition=OpPartition(input=1, dim=0))
        elif input1.name.endswith('down_proj.weight'):
            # down_proj
            yield OpPlan(node, partition=OpPartition(input=1, dim=1))


def megatron_ffn_policy_auto(graph, cfg):
    from nnscaler.policies import OpPlan, OpPartition

    linear_rank = 0
    for node in get_pas_ops(graph):
        if FFN not in node.module_class_chain: # work on FFN module
            continue

        if node.fn == torch.nn.functional.linear:
            if linear_rank in [0, 1]:
                # gate_proj/up_proj
                yield OpPlan(node, partition=OpPartition(input=1, dim=0))
            else:
                assert linear_rank == 2
                # down_proj
                yield OpPlan(node, partition=OpPartition(input=1, dim=1))
            linear_rank += 1
        else:
            # other ops
            yield OpPlan(node, partition='auto')


def cpu_offload_ffn_policy(graph, cfg):
    for plan in megatron_ffn_policy(graph, cfg):
        plan.offload_id = 0
        yield plan


@replace_all_device_with('cpu')
def test_codegen_fn_cpu_offload(tmp_path):
    parallelize(
        FnPolicyModule(),
        {'x': torch.randn(2, 4)},
        cpu_offload_ffn_policy,
        ComputeConfig(2, 2),
        gen_savedir=tmp_path,
        load_module=False,
    )

    for rank in range(2):
        assert len(_gencode_contains(
            tmp_path,
            FnPolicyModule,
            rank,
            r'with self\.cpu_offloading_hooks\(\):',
        )) == 1


@replace_all_device_with('cpu')
def test_codegen_fn_cpu_offload_zero3(tmp_path):
    parallelize(
        FnPolicyModule(),
        {'x': torch.randn(2, 4)},
        cpu_offload_ffn_policy,
        ComputeConfig(1, 2, use_zero=3),
        gen_savedir=tmp_path,
        load_module=False,
    )

    assert _gencode_contains(
        tmp_path,
        FnPolicyModule,
        0,
        r'with self\.save_params_hooks\(\):',
    )
    assert _gencode_contains(
        tmp_path,
        FnPolicyModule,
        0,
        r'with self\.cpu_offloading_hooks\(\):',
    )


def recompute_ffn_policy(graph, cfg):
    for plan in megatron_ffn_policy(graph, cfg):
        plan.recompute_id = 0
        yield plan


@replace_all_device_with('cpu')
def test_codegen_fn_recompute_with_workers(tmp_path):
    """
    Codegen workers unpickle the execution plan, and grouping a recompute region
    (`IRSegment.create_segment`) reads the devices of adapter tensors, which come from their cells.
    """
    parallelize(
        FnPolicyModule(),
        {'x': torch.randn(2, 4)},
        recompute_ffn_policy,
        ComputeConfig(2, 2),
        gen_savedir=tmp_path,
        load_module=False,
        max_workers=2,
    )
    for rank in range(2):
        assert len(_gencode_contains(tmp_path, FnPolicyModule, rank, r'nnscaler\.runtime\.function\.checkpoint\(')) == 1


def _cpu_offload_runtime_worker(tempdir):
    init_distributed()
    model = FnPolicyModule()
    expected_input = torch.randn(2, 4, requires_grad=True)
    expected_output = model(expected_input)
    expected_output.sum().backward()

    parallel_model = parallelize(
        model,
        {'x': torch.randn(2, 4)},
        cpu_offload_ffn_policy,
        ComputeConfig(1, 1),
        gen_savedir=tempdir,
        instance_name='cpu_offload_runtime',
        load_module=True,
    )
    actual_input = expected_input.detach().clone().requires_grad_()
    actual_output = parallel_model(actual_input)
    actual_output.sum().backward()

    assert torch.allclose(actual_output, expected_output)
    assert torch.allclose(actual_input.grad, expected_input.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='lack of gpu devices')
def test_codegen_fn_cpu_offload_runtime(tmp_path):
    launch_torchrun(1, _cpu_offload_runtime_worker, str(tmp_path))


@replace_all_device_with('cpu')
@pytest.mark.parametrize('policy', [megatron_ffn_policy, megatron_ffn_policy_auto])
def test_codegen_fn(tmp_path, policy):
    parallelize(
        FnPolicyModule(),
        {'x': torch.randn(2, 4)},
        policy,
        ComputeConfig(2, 4),
        gen_savedir=tmp_path,
        load_module=False
    )
    for rank in range(4):
        module_class = _load_parallel_module_class(FnPolicyModule, gen_savedir=tmp_path, rank=rank)

        fullmap = {m.orig_name: m for m in module_class.attr_meta_maps[rank].values()}
        assert fullmap['ffn.gate_proj.weight'].shape == (8, 4) and fullmap['ffn.gate_proj.weight'].sub_shape == (4, 4)
        assert fullmap['ffn.up_proj.weight'].shape == (8, 4) and fullmap['ffn.up_proj.weight'].sub_shape == (4, 4)
        assert fullmap['ffn.down_proj.weight'].shape == (4, 8) and fullmap['ffn.down_proj.weight'].sub_shape == (4, 4)

        # will generate two communication ops
        # one for ffn input
        assert _gencode_contains(tmp_path, FnPolicyModule, rank, f'nnscaler.runtime.adapter.nn.identity_allreduce')
        # one for ffn output
        assert _gencode_contains(tmp_path, FnPolicyModule, rank, f'nnscaler.runtime.adapter.nn.allreduce_identity')

        assert len(_gencode_contains(tmp_path, FnPolicyModule, rank, f'nnscaler.runtime.adapter.nn.')) == 2

        # Generated code of rank 0 should looks like:

    #    def __init__(self, init_params=True, build_buckets=True, *args, async_op=False, max_bucket_size_bytes=None, zero_use_reduce_scatter=False, **kwargs):
    #         super().__init__()
    #         # communication groups
    #         self.init_group(ranks=[0, 1])

    #         self.register_parameter('ffn_gate_proj_weight_49', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_gate_proj_weight_49', 5, True, 'ffn.gate_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_up_proj_weight_63', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_up_proj_weight_63', 11, True, 'ffn.up_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_down_proj_weight_77', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_down_proj_weight_77', 17, True, 'ffn.down_proj.weight', (4, 8), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self._post_init(init_params, build_buckets)

    #     def segment118(self, x_25):
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/test_gencode.py", line 1653, in forward,  x = x * 2
    #         mul_27 = torch.mul(x_25, 2)
    #         del x_25
    #         mul_27 = nnscaler.runtime.adapter.nn.identity_allreduce(mul_27, ranks=[0, 1])
    #         # created at IRAdapterGener:local_consumer_multiref
    #         mul_85, mul_89 = nnscaler.runtime.function.multiref(mul_27, times=2)
    #         del mul_27
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/common.py", line 119, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_51 = torch.nn.functional.linear(mul_85, self.ffn_gate_proj_weight_49, bias=None)
    #         del mul_85
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/common.py", line 119, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         tanh_59 = torch.tanh(linear_51)
    #         del linear_51
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/common.py", line 119, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_1_65 = torch.nn.functional.linear(mul_89, self.ffn_up_proj_weight_63, bias=None)
    #         del mul_89
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/common.py", line 119, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         mul_1_73 = torch.mul(tanh_59, linear_1_65)
    #         del tanh_59, linear_1_65
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/common.py", line 119, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_2_79 = torch.nn.functional.linear(mul_1_73, self.ffn_down_proj_weight_77, bias=None)
    #         del mul_1_73
    #         linear_2_35 = nnscaler.runtime.adapter.nn.allreduce_identity(linear_2_79, ranks=[0, 1])
    #         del linear_2_79
    #         # File "/home/weijiangxu/MagicCube/tests/parallel_module/test_gencode.py", line 1655, in forward,  x = x + 3
    #         add_26 = torch.add(linear_2_35, 3, alpha=1)
    #         del linear_2_35
    #         return add_26


class FFNDropout(torch.nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = torch.nn.Tanh()
        self.dropout = torch.nn.Dropout(p=0.1)

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return self.dropout(down_proj)


class FnPolicyModuleList(torch.nn.Module):
    def __init__(self, ffn_layers=2):
        super().__init__()
        self.ffn = torch.nn.ModuleList([
            FFNDropout(4, 8) for _ in range(ffn_layers)
        ])

    def forward(self, x):
        x = x * 2
        for ffn in self.ffn:
            x = ffn(x)
        x = x + 3
        return torch.sum(x) # make sure output is scalar loss (required by pipeline parallelism)


def megatron_ffn_policy_list(graph, cfg):
    from nnscaler.policies import OpPlan, OpPartition, get_layer_index, get_called_self_module_name

    for node in get_pas_ops(graph):
        if FFNDropout not in node.module_class_chain: # work on FFN module
            continue

        ffn_idx = get_layer_index(node.fqn)
        module_called = get_called_self_module_name(node.call_expr)

        if node.fn == torch.nn.functional.linear:
            if module_called in ['gate_proj', 'up_proj']:
                # gate_proj/up_proj
                yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition=OpPartition(input=1, dim=0))
            else:
                # down_proj
                yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition=OpPartition(input=1, dim=1))
        else:
            # other ops
            yield OpPlan(node, recompute_id=ffn_idx, stage_id=ffn_idx, partition='auto')


def megatron_ffn_offload_policy_list(graph, cfg):
    for plan in megatron_ffn_policy_list(graph, cfg):
        plan.offload_id = plan.recompute_id
        plan.recompute_id = -1
        yield plan


def pipeline_cpu_offload_prefetch_policy(graph, cfg):
    from nnscaler.policies import OpPlan, get_layer_index

    for node in get_pas_ops(graph):
        if FFNDropout in node.module_class_chain:
            ffn_idx = get_layer_index(node.fqn)
            yield OpPlan(node, offload_id=ffn_idx, stage_id=ffn_idx // 2)


@replace_all_device_with('cpu')
def test_codegen_fn_cpu_offload_multiple_blocks(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        pipeline_cpu_offload_prefetch_policy,
        ComputeConfig(2, 2),
        gen_savedir=tmp_path,
        load_module=False,
    )

    for rank in range(2):
        assert len(_gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'with self\.cpu_offloading_hooks\(\):',
        )) == 2


@replace_all_device_with('cpu')
def test_codegen_fn_pipeline_cpu_offload(tmp_path):
    instance_name = 'cpu_offload_pipeline'
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_offload_policy_list,
        ComputeConfig(4, 4, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
            }
        ),
        gen_savedir=tmp_path,
        instance_name=instance_name,
        load_module=False,
    )

    for rank in range(4):
        assert len(_gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'with self\.cpu_offloading_hooks\(\):',
            instance_name=instance_name,
        )) == 1
        assert not _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'nnscaler\.runtime\.function\.checkpoint\(',
            instance_name=instance_name,
        )


def _pipeline_cpu_offload_runtime_worker(tempdir):
    import nnscaler.runtime.cpu_offloading as cpu_offloading

    init_distributed()
    model = FnPolicyModuleList(ffn_layers=4)
    parallel_model = parallelize(
        model,
        {'x': torch.randn(4, 4)},
        pipeline_cpu_offload_prefetch_policy,
        ComputeConfig(2, 2, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
            }
        ),
        gen_savedir=tempdir,
        instance_name='cpu_offload_pipeline_runtime',
        load_module=True,
    )

    rank = torch.distributed.get_rank()
    assert len(_gencode_contains(
        tempdir,
        FnPolicyModuleList,
        rank,
        r'with self\.cpu_offloading_hooks\(\):',
        instance_name='cpu_offload_pipeline_runtime',
    )) == 2

    contexts = []
    early_prefetched = set()
    original_context = cpu_offloading.CPUOffloadContext

    class RecordingContext(original_context):
        def __init__(self, module, prefetch_level):
            super().__init__(module, prefetch_level)
            self.handle_ids = []
            contexts.append(self)

        def _pack(self, tensor):
            packed = super()._pack(tensor)
            if isinstance(packed, cpu_offloading._OffloadedTensor):
                self.handle_ids.append(id(packed))
            return packed

        def _unpack(self, value):
            if (
                isinstance(value, cpu_offloading._OffloadedTensor)
                and value.storage.device_tensor is not None
            ):
                early_prefetched.add(id(value))
            return super()._unpack(value)

    cpu_offloading.CPUOffloadContext = RecordingContext
    samples = [torch.randn(4, 4) for _ in range(2)]
    try:
        parallel_model.train_step(samples)
    finally:
        cpu_offloading.CPUOffloadContext = original_context

    assert len(contexts) == 4
    for context in (contexts[0], contexts[2]):
        assert any(handle_id in early_prefetched for handle_id in context.handle_ids)
    assert all(param.grad is not None for param in parallel_model.parameters())
    assert all(torch.isfinite(param.grad).all() for param in parallel_model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_pipeline_cpu_offload_runtime(tmp_path):
    launch_torchrun(2, _pipeline_cpu_offload_runtime_worker, str(tmp_path))


@replace_all_device_with('cpu')
def test_codegen_fn_pipeline(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        # 'pp',
        megatron_ffn_policy_list,
        ComputeConfig(4, 4, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )

    for rank in range(4):
        module_class = _load_parallel_module_class(FnPolicyModuleList, gen_savedir=tmp_path, rank=rank)

        fullmap = {m.orig_name: m for m in module_class.attr_meta_maps[rank].values()}
        tp_idx = rank // 2
        assert fullmap[f'ffn.{tp_idx}.gate_proj.weight'].shape == (8, 4) and fullmap[f'ffn.{tp_idx}.gate_proj.weight'].sub_shape == (4, 4)
        assert fullmap[f'ffn.{tp_idx}.up_proj.weight'].shape == (8, 4) and fullmap[f'ffn.{tp_idx}.up_proj.weight'].sub_shape == (4, 4)
        assert fullmap[f'ffn.{tp_idx}.down_proj.weight'].shape == (4, 8) and fullmap[f'ffn.{tp_idx}.down_proj.weight'].sub_shape == (4, 4)

        # will generate two communication ops
        # one for ffn input
        if tp_idx == 0:
            assert not _gencode_contains(tmp_path, FnPolicyModuleList, rank, f'nnscaler.runtime.adapter.nn.identity_allreduce')
        else:
            assert _gencode_contains(tmp_path, FnPolicyModuleList, rank, f'nnscaler.runtime.adapter.nn.identity_allreduce')
        # one for ffn output
        assert _gencode_contains(tmp_path, FnPolicyModuleList, rank, f'nnscaler.runtime.adapter.nn.allreduce_identity')

        if tp_idx == 0:
            assert len(_gencode_contains(tmp_path, FnPolicyModuleList, rank, f'nnscaler.runtime.adapter.nn.')) == 1
        else:
            assert len(_gencode_contains(tmp_path, FnPolicyModuleList, rank, f'nnscaler.runtime.adapter.nn.')) == 2
        assert len(_gencode_contains(tmp_path, FnPolicyModuleList, rank, r'nnscaler\.runtime\.function\.checkpoint\(recompute')) == 1
        assert len(_gencode_contains(tmp_path, FnPolicyModuleList, rank, r'def recompute\(')) == 1


    # Generated code of rank 0 looks like:
    # class GenModel(nnscaler.runtime.module.ParallelModule):
    #     use_scheduler = True
    #     nmicros_per_scheduler_step = 2
    #     rank = 0
    #     world_size = 4

    #     def __init__(self, init_params=True, build_buckets=True, *args, async_op=False, max_bucket_size_bytes=None, zero_use_reduce_scatter=False, **kwargs):
    #         super().__init__()
    #         # communication groups
    #         self.init_group(ranks=[0, 1])
    #         self.init_group(ranks=[2, 3])

    #         self.register_parameter('ffn_0_gate_proj_weight_168', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_gate_proj_weight_168', 5, True, 'ffn.0.gate_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_0_up_proj_weight_182', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_up_proj_weight_182', 11, True, 'ffn.0.up_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_0_down_proj_weight_196', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_down_proj_weight_196', 17, True, 'ffn.0.down_proj.weight', (4, 8), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self._post_init(init_params, build_buckets)

    #     def segment79(self, x_49):
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 243, in forward,  x = x * 2
    #         mul_51 = torch.mul(x_49, 2)
    #         del x_49
    #         mul_51 = nnscaler.runtime.adapter.nn.identity_allreduce(mul_51, ranks=[0, 1])

    #         def recompute(mul_51):
    #             # created at IRAdapterGener:local_consumer_multiref
    #             mul_246, mul_250 = nnscaler.runtime.function.multiref(mul_51, times=2)
    #             del mul_51
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_170 = torch.nn.functional.linear(mul_246, self.ffn_0_gate_proj_weight_168, bias=None)
    #             del mul_246
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             tanh_178 = torch.tanh(linear_170)
    #             del linear_170
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_1_184 = torch.nn.functional.linear(mul_250, self.ffn_0_up_proj_weight_182, bias=None)
    #             del mul_250
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             mul_1_192 = torch.mul(tanh_178, linear_1_184)
    #             del tanh_178, linear_1_184
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_2_198 = torch.nn.functional.linear(mul_1_192, self.ffn_0_down_proj_weight_196, bias=None)
    #             del mul_1_192
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             ffn_0_dropout_training_21 = self.training
    #             linear_2_59 = nnscaler.runtime.adapter.nn.allreduce_identity(linear_2_198, ranks=[0, 1])
    #             del linear_2_198
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             dropout_60 = torch.
    # nn.functional.dropout(linear_2_59, p=0.1, training=ffn_0_dropout_training_21, inplace=False)
    #             del linear_2_59
    #             return dropout_60

    #         dropout_60 = nnscaler.runtime.function.checkpoint(recompute, mul_51)
    #         return dropout_60

    #     def adapter196(self, dropout_60):
    #         dropout_236 = nnscaler.runtime.adapter.chunk(dropout_60, dim=1, ranks=[0, 1])
    #         _ = nnscaler.runtime.adapter.move(dropout_236, shape=(4, 2), dtype=torch.float32, src=0, dst=2)
    #         return

    #     def adapter207(self):
    #         gdropout_242 = nnscaler.runtime.adapter.move((), shape=(4, 2), dtype=torch.float32, src=2, dst=0)
    #         gdropout_85 = nnscaler.runtime.adapter.all_gather(gdropout_242, dim=1, ranks=[0, 1])
    #         return gdropout_85

    #     def adapter160(self):
    #         sum_1_50 = nnscaler.runtime.adapter.move((), shape=(), dtype=torch.float32, src=2, dst=0)
    #         return sum_1_50

    #     def _forward_impl(self, *args, **kwargs):
    #         raise NotImplementedError("Code of forward is not generated. You should use module.train_step/module.infer_step instead.")

    # ########## Generated Schedule Code ###########
    # import torch
    # import nnscaler

    # def _train_step(model, dataloader_71):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False
    #     model.zero_grad()
    #     x_49 = next(*(dataloader_71, ))
    #     dropout_60 = nnscaler.runtime.executor.fexecute('segment79', model.segment79, *(x_49, ), requires_grad=True)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter196, *(dropout_60, ), requires_grad=False)
    #     x_278 = next(*(dataloader_71, ))
    #     dropout_286 = nnscaler.runtime.executor.fexecute('segment79', model.segment79, *(x_278, ), requires_grad=True)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter196, *(dropout_286, ), requires_grad=False)
    #     gdropout_85 = nnscaler.runtime.executor.aexecute(model.adapter207, *(), requires_grad=False)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = True
    #     gx_73 = nnscaler.runtime.executor.backward('segment79', (x_49, ), (dropout_60, ), (gdropout_85, ))
    #     del x_49, dropout_60, gdropout_85, gx_73
    #     gdropout_287 = nnscaler.runtime.executor.aexecute(model.adapter207, *(), requires_grad=False)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = False
    #     gx_279 = nnscaler.runtime.executor.backward('segment79', (x_278, ), (dropout_286, ), (gdropout_287, ))
    #     del x_278, dropout_286, gdropout_287, gx_279
    #     sum_1_50 = nnscaler.runtime.executor.aexecute(model.adapter160, *(), requires_grad=True)
    #     sum_1_306 = nnscaler.runtime.executor.aexecute(model.adapter160, *(), requires_grad=True)

    # def _infer_step(model, dataloader_71):
    #     _ = None
    #     x_49 = next(*(dataloader_71, ))
    #     dropout_60 = nnscaler.runtime.executor.fexecute('segment79', model.segment79, *(x_49, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter196, *(dropout_60, ), requires_grad=False)
    #     x_278 = next(*(dataloader_71, ))
    #     dropout_286 = nnscaler.runtime.executor.fexecute('segment79', model.segment79, *(x_278, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter196, *(dropout_286, ), requires_grad=False)
    #     sum_1_50 = nnscaler.runtime.executor.aexecute(model.adapter160, *(), requires_grad=False)
    #     sum_1_306 = nnscaler.runtime.executor.aexecute(model.adapter160, *(), requires_grad=False)
    #     return sum_1_50, sum_1_306
    assert True


def _build_explicit_fbw(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
    backward_mids: Optional[Iterable[int]] = None,
    weight_stream_context: Optional[StreamContext] = None,
) -> SchedulePlan:
    """Build a simple schedule with explicitly separated I and W actions.

    This is a test helper rather than a performance-oriented pipeline
    scheduler. It creates three non-overlapping waves:

    1. All microbatches run forward through the stages in pipeline order.
    2. Microbatches listed in ``backward_mids`` run input-backward through the
       stages in reverse pipeline order.
    3. The same microbatches run weight-backward on every stage.

    For logical stage ``s``, microbatch ``m``, and position ``order`` of ``m``
    in ``backward_mids``, the start steps are:

    .. code-block:: text

        F(s, m):                  m + s
        I(s, backward_mids[order]):
            num_microbatches + num_stages - 1
            + order + (num_stages - 1 - s)
        W(s, backward_mids[order]):
            2 * (num_microbatches + num_stages - 1) + order

    For two stages and two microbatches, the default ordering is equivalent to:

    .. code-block:: text

        step:     0    1    2    3    4    5    6    7
        stage 0: 0F0  0F1  ---  ---  0I0  0I1  0W0  0W1
        stage 1: ---  1F0  1F1  1I0  1I1  ---  1W0  1W1

    ``backward_mids`` controls both which microbatches receive explicit I/W
    actions and their per-segment consumption order. Passing ``None`` selects
    every microbatch in ascending order, which matches the FIFO order in which
    forward states were produced. Passing a subset leaves the other
    microbatches without backward actions so a caller can append full B actions
    and construct a mixed B/I/W schedule. Passing a reordered iterable, such as
    ``reversed(range(num_microbatches))``, deliberately creates a non-FIFO
    schedule for validation tests.

    Weight actions for different stages share a step because stages are placed
    on disjoint device groups in these tests. For a given stage, their order is
    still exactly the order of ``backward_mids``. I actions are scheduled far
    enough before W actions that every ``F -> I -> W`` dependency holds unless
    a caller intentionally mutates the returned plan.

    The helper intentionally does not call :meth:`SchedulePlan.finish`.
    Callers may first add duplicate actions, append full backward actions, or
    insert actions at specific steps to exercise validation boundaries; the
    caller then invokes ``finish()`` and asserts whether the resulting schedule
    is accepted or rejected.

    Args:
        graph: Staged training graph whose forward segments and backward
            mirrors are already available.
        num_microbatches: Number of forward microbatches in the schedule. Must
            be positive.
        num_stages: Expected number of forward segments in ``graph``.
        backward_mids: Optional iterable defining the microbatches and order for
            explicit I/W actions. Defaults to all microbatches in ascending
            order.
        weight_stream_context: Optional stream context attached to every W
            action, for example to record an event after W.

    Returns:
        An unfinished :class:`SchedulePlan` ready for a test-specific mutation
        or a final ``finish()`` call.

    Raises:
        ValueError: If ``num_microbatches`` is not positive.
        AssertionError: If the graph's number of forward segments differs from
            ``num_stages``.
    """
    if num_microbatches <= 0:
        raise ValueError(f'expected num_microbatches > 0, but got {num_microbatches}')
    forward_segments = [
        segment
        for segment in graph.select(ntype=IRSegment, flatten=False)
        if segment.isfw()
    ]
    assert len(forward_segments) == num_stages

    schedule = SchedulePlan(graph, num_microbatches)
    for mid in range(num_microbatches):
        for stage, segment in enumerate(forward_segments):
            schedule.add_segment(segment, mid, mid + stage)

    input_start = num_microbatches + num_stages - 1
    backward_mids = list(range(num_microbatches) if backward_mids is None else backward_mids)
    for order, mid in enumerate(backward_mids):
        for stage, segment in enumerate(reversed(forward_segments)):
            schedule.add_segment(
                segment.mirror,
                mid,
                input_start + order + stage,
                action=ScheduleAction.BACKWARD_INPUT,
            )

    weight_start = input_start + num_microbatches + num_stages - 1
    for order, mid in enumerate(backward_mids):
        for segment in forward_segments:
            schedule.add_segment(
                segment.mirror,
                mid,
                weight_start + order,
                stream_context=weight_stream_context,
                action=ScheduleAction.BACKWARD_WEIGHT,
            )
    return schedule


def sched_explicit_fbw(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    schedule = _build_explicit_fbw(graph, num_microbatches, num_stages)
    schedule.finish()
    return schedule


def sched_explicit_fbw_non_fifo(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        backward_mids=reversed(range(num_microbatches)),
    )
    schedule.finish()
    return schedule


def sched_explicit_fbw_duplicate(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    schedule = _build_explicit_fbw(graph, num_microbatches, num_stages)
    forward_segment = next(
        segment
        for segment in graph.select(ntype=IRSegment, flatten=False)
        if segment.isfw()
    )
    schedule.add_segment(
        forward_segment.mirror,
        0,
        schedule.nsteps,
        action=ScheduleAction.BACKWARD_INPUT,
    )
    schedule.finish()
    return schedule


def sched_explicit_fbw_mixed(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    if num_microbatches != 2:
        raise ValueError('mixed test schedule requires two microbatches')
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        backward_mids=[0],
    )
    forward_segments = [
        segment
        for segment in graph.select(ntype=IRSegment, flatten=False)
        if segment.isfw()
    ]
    backward_start = schedule.nsteps
    for stage, segment in enumerate(reversed(forward_segments)):
        schedule.add_segment(
            segment.mirror,
            1,
            backward_start + stage,
            action=ScheduleAction.BACKWARD,
        )
    schedule.finish()
    return schedule


def sched_explicit_fbw_mixed_non_fifo_weight(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
) -> SchedulePlan:
    if num_microbatches != 2:
        raise ValueError('mixed test schedule requires two microbatches')
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        backward_mids=[0],
    )
    forward_segments = [
        segment
        for segment in graph.select(ntype=IRSegment, flatten=False)
        if segment.isfw()
    ]
    weight_start = min(
        schedule.start(block)
        for block in schedule.all_blocks()
        if block.action == ScheduleAction.BACKWARD_WEIGHT
    )
    for stage, segment in enumerate(reversed(forward_segments)):
        schedule.insert_step(
            weight_start + stage,
            segment.mirror,
            1,
            action=ScheduleAction.BACKWARD,
        )
    schedule.finish()
    return schedule


def sched_explicit_fbw_with_weight_events(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
) -> SchedulePlan:
    """Every W records `w_done`; result broadcast adapters wait for it."""
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        weight_stream_context=StreamContext(record_events=['w_done']),
    )
    schedule.stream_config = StreamConfig(
        result_broadcast=StreamContext(wait_events=['w_done']),
    )
    schedule.finish()
    return schedule


def sched_explicit_fbw_with_recording_adapters(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
) -> SchedulePlan:
    """W runs on `comp`; result broadcast adapters wait `comp` and record `done`.

    The adapter itself does not need W, but its recorded event covers W through
    the stream wait, so a later waiter of `done` relies on W being finished.
    """
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        weight_stream_context=StreamContext(stream='comp'),
    )
    schedule.stream_config = StreamConfig(
        result_broadcast=StreamContext(stream='comm', wait_streams=['comp'], record_events=['done']),
    )
    schedule.finish()
    return schedule


def sched_explicit_fbw_with_comp_weights(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
) -> SchedulePlan:
    """Explicit I/W schedule whose W actions run on the `comp` stream."""
    schedule = _build_explicit_fbw(
        graph,
        num_microbatches,
        num_stages,
        weight_stream_context=StreamContext(stream='comp'),
    )
    schedule.finish()
    return schedule


def forward_only_first_stage_policy(graph, cfg):
    """Stage 0 holds only the parameter-free ops before the first FFN.

    Its input does not require grad, so staging creates no backward segment for it.
    """
    from nnscaler.policies import OpPlan, get_layer_index
    seen_ffn = False
    for node in get_pas_ops(graph):
        if FFNDropout in node.module_class_chain:
            seen_ffn = True
            yield OpPlan(node, stage_id=1 + get_layer_index(node.fqn))
        else:
            yield OpPlan(node, stage_id=2 if seen_ffn else 0)


def sched_fb_skip_forward_only(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    """Sequential F then B schedule that runs only F for segments without a backward."""
    forward_segments = [
        segment
        for segment in graph.select(ntype=IRSegment, flatten=False)
        if segment.isfw()
    ]
    schedule = SchedulePlan(graph, num_microbatches)
    for mid in range(num_microbatches):
        for stage, segment in enumerate(forward_segments):
            schedule.add_segment(segment, mid, mid + stage)
    backward_start = num_microbatches + num_stages - 1
    for mid in range(num_microbatches):
        for stage, segment in enumerate(reversed(forward_segments)):
            if segment.mirror is not None:
                schedule.add_segment(segment.mirror, mid, backward_start + mid + stage)
    schedule.finish()
    return schedule


def sched_1f1b_multi_stream(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    if num_microbatches <= 0:
        raise ValueError(f"expected num_microbatches > 0, but got {num_microbatches} ")
    segments: List[IRSegment] = graph.select(ntype=IRSegment, flatten=False)
    fsegs = [seg for seg in segments if seg.isfw()]
    assert len(fsegs) == num_stages, f"Mismatch of forward segment number ({len(fsegs)}) with num_stages ({num_stages})"

    # describe schedule
    sched = SchedulePlan(graph, num_microbatches)
    comm_sc = StreamContext(stream='comm',wait_streams=['comp'])
    comp_sc = StreamContext(stream='comp', wait_streams=['comm'])
    sched.stream_config = StreamConfig(
        dataloader=comp_sc,
        zero_grad=comp_sc,
        inter_segment_move=comm_sc,
        result_broadcast=comm_sc,
        grad_reduce=comm_sc,
    )

    wait_steps = [sid for sid in range(num_stages)]
    bw_ofst = [num_stages - 1 - sid for sid in range(num_stages)]
    total_steps = num_microbatches * 2 + (num_stages - 1) * 2

    for step in range(total_steps):
        for sid in range(num_stages):
            ofst = wait_steps[sid]
            if step < ofst: continue
            fw_idx = (step - ofst) // 2
            # forward or backward segment
            segment = fsegs[sid] if (step - ofst) % 2 == 0 else fsegs[sid].mirror
            mb_idx = fw_idx if (step - ofst) % 2 == 0 else fw_idx - bw_ofst[sid]
            # append for execution
            if mb_idx < 0 or mb_idx >= num_microbatches: continue
            sched.add_segment(segment, mb_idx, step, stream_context=comp_sc)
    sched.finish()
    return sched


def sched_1f1b_multi_stream_reducer_no_wait(
    graph: IRGraph,
    num_microbatches: int,
    num_stages: int,
) -> SchedulePlan:
    """Like `sched_1f1b_multi_stream`, but the reducer on `comm` has no wait of its own.

    It relies on the earlier adapters on `comm` having waited `comp` after W.
    """
    schedule = sched_1f1b_multi_stream(graph, num_microbatches, num_stages)
    config = schedule.stream_config
    schedule.stream_config = StreamConfig(
        dataloader=config.dataloader,
        zero_grad=config.zero_grad,
        inter_segment_move=config.inter_segment_move,
        result_broadcast=config.result_broadcast,
        grad_reduce=StreamContext(stream='comm'),
    )
    return schedule


def sched_1f1b_plan_local_streams(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    sched = sched_1f1b_multi_stream(graph, num_microbatches, num_stages)
    sched.stream_config = StreamConfig(
        dataloader=StreamContext(stream=f'dataloader_{num_microbatches}'),
        inter_segment_move=StreamContext(stream=f'adapter_{num_microbatches}'),
        result_broadcast=StreamContext(stream=f'adapter_{num_microbatches}'),
    )
    return sched


@replace_all_device_with('cpu')
def test_codegen_multi_scheduler_plan_local_streams(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True,
            pas_config={
                'pipeline_nmicros': [2, 4],
                'pipeline_size': 2,
                'pipeline_scheduler': sched_1f1b_plan_local_streams,
            }
        ),
        gen_savedir=tmp_path,
        load_module=False,
    )

    for rank in range(8):
        train_step_2, = _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r'def _train_step_2\([^)]*\):\n([\s\S]*?)\ndef _infer_step_2',
        )
        train_step_4, = _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r'def _train_step_4\([^)]*\):\n([\s\S]*?)\ndef _infer_step_4',
        )

        assert "get_stream('dataloader_2')" in train_step_2
        assert "get_stream('adapter_2')" in train_step_2
        assert "get_stream('dataloader_4')" not in train_step_2
        assert "get_stream('adapter_4')" not in train_step_2

        assert "get_stream('dataloader_4')" in train_step_4
        assert "get_stream('adapter_4')" in train_step_4
        assert "get_stream('dataloader_2')" not in train_step_4
        assert "get_stream('adapter_2')" not in train_step_4


@replace_all_device_with('cpu')
def test_codegen_zero_bubble_multi_scheduler(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(
            4,
            8,
            use_end2end=True,
            use_async_comm=True,
            pas_config={
                'pipeline_nmicros': [2, 4],
                'pipeline_size': 2,
                'pipeline_scheduler': sched_zero_bubble_with_hooks,
            },
        ),
        gen_savedir=tmp_path,
        load_module=False,
    )

    for num_microbatches in (2, 4):
        has_weight_before_last_input = False
        for rank in range(8):
            train_step, = _gencode_contains(
                tmp_path,
                FnPolicyModuleList,
                rank,
                rf'def _train_step_{num_microbatches}\([^)]*\):\n([\s\S]*?)\ndef _infer_step_{num_microbatches}',
            )
            assert train_step.count('executor.backward_input(') == num_microbatches
            assert train_step.count('executor.backward_weight(') == num_microbatches
            assert len(re.findall(
                r'executor\.backward_weight\([^\n]+\)\n'
                r'\s+nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_mirror_post_hook, [^\n]+\)\n'
                r'\s+del ',
                train_step,
            )) == num_microbatches
            has_weight_before_last_input |= (
                train_step.find('executor.backward_weight(')
                < train_step.rfind('executor.backward_input(')
            )
            if rank == 0:
                input_positions = [
                    match.start()
                    for match in re.finditer(r'executor\.backward_input\(', train_step)
                ]
                weight_positions = [
                    match.start()
                    for match in re.finditer(r'executor\.backward_weight\(', train_step)
                ]
                recv_positions = [
                    match.start()
                    for match in re.finditer(
                        r'\w+ = nnscaler\.runtime\.executor\.aexecute\('
                        r'model\.adapter\d+, \*\(\), requires_grad=False\)',
                        train_step,
                    )
                ]
                assert any(
                    input_pos < recv_pos < weight_pos
                    for input_pos, weight_pos in zip(input_positions, weight_positions)
                    for recv_pos in recv_positions
                )
        assert has_weight_before_last_input


@replace_all_device_with('cpu')
@pytest.mark.parametrize(
    ('pipeline_scheduler', 'use_fbw'),
    [
        ('zero_bubble', False),
        (sched_explicit_fbw, False),
        ('1f1b', True),
    ],
)
def test_codegen_rejects_zero3_fbw(tmp_path, pipeline_scheduler, use_fbw):
    with raises_with_cause(ValueError, match='not supported with ZeRO-3'):
        parallelize(
            FnPolicyModuleList(),
            {'x': torch.randn(4, 4)},
            megatron_ffn_policy_list,
            ComputeConfig(
                4,
                8,
                use_end2end=True,
                use_zero=3,
                use_fbw=use_fbw,
                pas_config={
                    'pipeline_nmicros': 2,
                    'pipeline_size': 2,
                    'pipeline_scheduler': pipeline_scheduler,
                },
            ),
            gen_savedir=tmp_path,
            load_module=False,
        )


@replace_all_device_with('cpu')
def test_codegen_rejects_zero3_directly_bound_schedule(tmp_path):
    # A traditional policy may bind the plan itself instead of going through
    # `apply_pipeline_scheduler`; the rejection must still apply.
    from tests.graph.schedule.test_interleaved_1f1b import Model, policy_zero_bubble
    with raises_with_cause(ValueError, match='not supported with ZeRO-3'):
        parallelize(
            Model(),
            {'x': torch.randn(2, 32)},
            policy_zero_bubble,
            ComputeConfig(2, 2, use_end2end=True, use_zero=3, pas_config=dict(n_micro_batches=4)),
            gen_savedir=tmp_path,
            load_module=False,
        )


@replace_all_device_with('cpu')
def test_codegen_keeps_event_adapters_after_weight(tmp_path):
    # Async adapter hoisting must not move a `wait_events` adapter ahead of the
    # W whose stream context records that event.
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_async_comm=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_explicit_fbw_with_weight_events,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(8):
        train_step, = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
        )
        records = [m.start() for m in re.finditer(r"get_event\('w_done'\)\.record\(\)", train_step)]
        waits = [m.start() for m in re.finditer(r"get_event\('w_done'\)\.wait\(\)", train_step)]
        assert len(records) == 2 and len(waits) == 2
        assert min(waits) > max(records)


@replace_all_device_with('cpu')
def test_codegen_keeps_transitively_recording_adapters_after_weight(tmp_path, monkeypatch):
    # W(comp) -> A(comm, wait_streams=['comp']) -> B(comm, record_events=['done']):
    # B records no wait itself, but `done` covers W through A's earlier stream wait.
    # B must stay after W, and if A is hoisted, `comm` must wait on `comp` again
    # after W before B records.
    # StreamConfig assigns one context to all result broadcast adapters, so give the
    # two lowered broadcast adapters (one per microbatch) different contexts here.
    wait_only = StreamContext(stream='comm', wait_streams=['comp'])
    record_only = StreamContext(stream='comm', record_events=['done'])
    place_adapters = SchedulePlan._place_adapters

    def place_adapters_with_split_contexts(self):
        place_adapters(self)
        for block in self._step_adapters[self.nsteps - 1]:
            if block.content not in self._dependency.recvers:
                block._stream_context = wait_only if block.mid == 0 else record_only

    monkeypatch.setattr(SchedulePlan, '_place_adapters', place_adapters_with_split_contexts)

    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_async_comm=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_explicit_fbw_with_comp_weights,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(4):
        train_step, = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
        )
        records = [m.start() for m in re.finditer(r"get_event\('done'\)\.record\(\)", train_step)]
        weights = [m.start() for m in re.finditer(r'executor\.backward_weight\(', train_step)]
        comp_waits = [m.start() for m in re.finditer(r"wait_stream\([^\n]*get_stream\('comp'\)\)", train_step)]
        assert len(records) == 1 and len(weights) == 2
        assert records[0] > max(weights)
        # `done` covers W only through a wait on `comp` issued after W;
        # hoisting A without waiting on `comp` again would lose the dependency.
        assert max(w for w in comp_waits if w < records[0]) > max(weights)


@replace_all_device_with('cpu')
def test_codegen_keeps_recording_adapters_after_weight(tmp_path):
    # An adapter that waits on W's stream and records an event carries W to
    # later waiters of that event, so it must not be hoisted ahead of W.
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_async_comm=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_explicit_fbw_with_recording_adapters,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(8):
        train_step, = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
        )
        records = [m.start() for m in re.finditer(r"get_event\('done'\)\.record\(\)", train_step)]
        weights = [m.start() for m in re.finditer(r'executor\.backward_weight\(', train_step)]
        assert len(records) == 2 and len(weights) == 2
        assert min(records) > max(weights)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('scheduler', [sched_fb_skip_forward_only, 'zero_bubble'])
def test_codegen_allows_forward_only_stage(tmp_path, scheduler):
    # A training plan may contain a stage without a backward segment; the
    # pairing and FIFO checks must skip it instead of rejecting the plan,
    # and zero_bubble must keep its F without emitting I/W for it.
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        forward_only_first_stage_policy,
        ComputeConfig(3, 3, use_end2end=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 3,
            'pipeline_scheduler': scheduler,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(3):
        # No `_infer_step` follows here, so the body runs to the next function or the end.
        train_step, = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'def _train_step\([^)]*\):\n([\s\S]*?)(?:\ndef |\Z)',
        )
        assert train_step.count('executor.fexecute(') == 2
        backwards = len(re.findall(r'executor\.backward(?:_input)?\(', train_step))
        assert backwards == (0 if rank == 0 else 2)
        if scheduler == 'zero_bubble':
            assert train_step.count('executor.backward_weight(') == (0 if rank == 0 else 2)


@replace_all_device_with('cpu')
def test_codegen_multi_stream_fbw_hoists_adapters(tmp_path):
    # `wait_streams` on adapters and segments is the standard multi-stream
    # pattern and must not stop adapters from being emitted ahead of W.
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_fbw=True, use_async_comm=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_1f1b_multi_stream,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    train_step, = _gencode_contains(
        tmp_path,
        FnPolicyModuleList,
        0,
        r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
    )
    input_positions = [m.start() for m in re.finditer(r'executor\.backward_input\(', train_step)]
    weight_positions = [m.start() for m in re.finditer(r'executor\.backward_weight\(', train_step)]
    recv_positions = [
        m.start()
        for m in re.finditer(
            r'\w+ = nnscaler\.runtime\.executor\.aexecute\('
            r'model\.adapter\d+, \*\(\), requires_grad=False\)',
            train_step,
        )
    ]
    assert len(input_positions) == len(weight_positions) == 2
    assert any(
        input_pos < recv_pos < weight_pos
        for input_pos, weight_pos in zip(input_positions, weight_positions)
        for recv_pos in recv_positions
    )


@replace_all_device_with('cpu')
def test_codegen_reorders_stream_waits_after_weight(tmp_path):
    # Adapters hoisted ahead of W waited on `comp` before W was enqueued; the
    # reducer on `comm` has no wait of its own, so `comm` must wait on `comp`
    # again after W before the reducer reads the gradients.
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_fbw=True, use_async_comm=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_1f1b_multi_stream_reducer_no_wait,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(8):
        train_step, = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            rank,
            r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
        )
        last_weight = train_step.rfind('executor.backward_weight(')
        reducer = re.search(r'aexecute\(model\.reducer\d+', train_step).start()
        assert re.search(
            r"wait_stream\([^\n]*get_stream\('comp'\)\)", train_step[last_weight:reducer],
        )


@replace_all_device_with('cpu')
def test_codegen_explicit_fbw_without_flag(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': sched_explicit_fbw,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )
    for rank in range(8):
        assert len(_gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r'nnscaler\.runtime\.executor\.backward_input\(',
        )) == 2
        assert len(_gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r'nnscaler\.runtime\.executor\.backward_weight\(',
        )) == 2


@replace_all_device_with('cpu')
@pytest.mark.parametrize(
    ('scheduler', 'use_fbw'),
    [
        (sched_explicit_fbw_non_fifo, False),
        (sched_explicit_fbw_duplicate, False),
        (sched_explicit_fbw_mixed_non_fifo_weight, True),
    ],
)
def test_codegen_rejects_invalid_explicit_fbw(tmp_path, scheduler, use_fbw):
    with raises_with_cause(AssertionError, match='schedule plan is not valid'):
        parallelize(
            FnPolicyModuleList(),
            {'x': torch.randn(4, 4)},
            megatron_ffn_policy_list,
            ComputeConfig(4, 8, use_end2end=True, use_fbw=use_fbw, pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
                'pipeline_scheduler': scheduler,
            }),
            gen_savedir=tmp_path,
            load_module=False,
        )


@replace_all_device_with('cpu')
@pytest.mark.parametrize(
    ('scheduler', 'use_fbw'),
    [
        (sched_explicit_fbw_mixed, False),
        (sched_explicit_fbw_mixed, True),
        (sched_explicit_fbw_mixed_non_fifo_weight, False),
    ],
)
def test_codegen_allows_valid_mixed_fbw(tmp_path, scheduler, use_fbw):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True, use_fbw=use_fbw, pas_config={
            'pipeline_nmicros': 2,
            'pipeline_size': 2,
            'pipeline_scheduler': scheduler,
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )


@replace_all_device_with('cpu')
def test_codegen_fn_pipeline_multi_streams(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        # 'pp',
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
                'pipeline_scheduler': sched_1f1b_multi_stream,
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )
    for rank in range(8):
        assert _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r"with torch.cuda.stream\(nnscaler.runtime.device.DeviceGroup\(\).get_stream\('comp'\)\):"
        )
        assert _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r"with torch.cuda.stream\(nnscaler.runtime.device.DeviceGroup\(\).get_stream\('comm'\)\):"
        )
        assert _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r"torch.cuda.current_stream\(\).wait_stream\(nnscaler.runtime.device.DeviceGroup\(\).get_stream\('comm'\)\)"
        )
        assert _gencode_contains(
            tmp_path, FnPolicyModuleList, rank,
            r"torch.cuda.current_stream\(\).wait_stream\(nnscaler.runtime.device.DeviceGroup\(\).get_stream\('comp'\)\)"
        )
    # The generated code should look like:
    # def _train_step(model, dataloader_69):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         model.zero_grad()
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_47 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_58 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_47, ), requires_grad=True)

    #     del x_47

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_58, ), requires_grad=False)

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_251 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_256 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_251, ), requires_grad=True)

    #     del x_251

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_256, ), requires_grad=False)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_79 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = True

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_58, ), (gdropout_79, ))

    #     del dropout_58, gdropout_79

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_257 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_256, ), (gdropout_257, ))

    #     del dropout_256, gdropout_257

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_48 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_275 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         _ = nnscaler.runtime.executor.aexecute(model.reducer462, *(), requires_grad=False)

    #     return sum_1_48, sum_1_275


def segment_pre_hook(module, meta, inputs, kwargs):
    print(f'segment pre_hook: {meta}')


def segment_post_hook(module, meta, inputs, kwargs, outputs):
    print(f'segment post_hook: {meta}')


def segment_mirror_pre_hook(module, meta, inputs, kwargs):
    print(f'segment pre_hook: {meta}')


def segment_mirror_post_hook(module, meta, inputs, kwargs, outputs):
    print(f'segment post_hook: {meta}')


def _set_segment_hooks(graph: IRGraph) -> None:
    segments: List[IRSegment] = graph.select(ntype=IRSegment, flatten=False)
    fsegs = [seg for seg in segments if seg.isfw()]
    for sid, seg in enumerate(fsegs):
        seg.pre_hook = segment_pre_hook
        seg.post_hook = segment_post_hook
        seg.hook_meta = f'stage{sid}'
        if seg.mirror is not None:
            seg.mirror.pre_hook = segment_mirror_pre_hook
            seg.mirror.post_hook = segment_mirror_post_hook
            seg.mirror.hook_meta = f'stage{sid}_mirror'


def sched_1f1b_with_hooks(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    from nnscaler.graph.schedule.predefined import PredefinedSched
    _set_segment_hooks(graph)
    return PredefinedSched.sched_1f1b(graph, num_microbatches, num_stages)


def sched_explicit_fbw_with_hooks(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    _set_segment_hooks(graph)
    return sched_explicit_fbw(graph, num_microbatches, num_stages)


def sched_zero_bubble_with_hooks(graph: IRGraph, num_microbatches: int, num_stages: int) -> SchedulePlan:
    from nnscaler.graph.schedule.predefined import PredefinedSched
    _set_segment_hooks(graph)
    return PredefinedSched.sched_zero_bubble(graph, num_microbatches, num_stages)


@replace_all_device_with('cpu')
@pytest.mark.parametrize('explicit_fbw', [False, True])
def test_codegen_fn_pipeline_segment_hooks(tmp_path, explicit_fbw):
    scheduler = sched_explicit_fbw_with_hooks if explicit_fbw else sched_1f1b_with_hooks
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 8, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
                'pipeline_scheduler': scheduler,
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )
    assert _gencode_contains(tmp_path, FnPolicyModuleList, 0,
        'import tests.test_policies'
    )
    assert len(_gencode_contains(
        tmp_path, FnPolicyModuleList, 0,
        r"nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_pre_hook, model, 'stage0', \(x_.*, \), {}\)"
    )) == 4
    assert len(_gencode_contains(
        tmp_path, FnPolicyModuleList, 0,
        r"nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_post_hook, model, 'stage0', \(x_.*, \), {}, dropout_.*\)"
    )) == 4
    assert len(_gencode_contains(
        tmp_path, FnPolicyModuleList, 0,
        r"nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_mirror_pre_hook, model, 'stage0_mirror', \(\(\), \(dropout_.*, \), \(gdropout_.*, \)\), {}\)"
    )) == 2
    assert len(_gencode_contains(
        tmp_path, FnPolicyModuleList, 0,
        r"nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_mirror_post_hook, model, 'stage0_mirror', \(\(\), \(dropout_.*, \), \(gdropout_.*, \)\), {}, _\)"
    )) == 2
    # the backward hooks receive the forward outputs, so those are not deallocated after the send
    assert not _gencode_contains(tmp_path, FnPolicyModuleList, 0, r'release_storage\(')
    if explicit_fbw:
        events = _gencode_contains(
            tmp_path,
            FnPolicyModuleList,
            0,
            r'(segment_mirror_pre_hook(?=, )|backward_input(?=\()|backward_weight(?=\()|segment_mirror_post_hook(?=, ))',
        )
        assert events == [
            'segment_mirror_pre_hook', 'backward_input',
            'segment_mirror_pre_hook', 'backward_input',
            'backward_weight', 'segment_mirror_post_hook',
            'backward_weight', 'segment_mirror_post_hook',
        ]


@replace_all_device_with('cpu')
def test_codegen_legacy_fbw_post_hook_lifetime(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(
            4,
            8,
            use_end2end=True,
            use_fbw=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
                'pipeline_scheduler': sched_1f1b_with_hooks,
            },
        ),
        gen_savedir=tmp_path,
        load_module=False,
    )
    train_step, = _gencode_contains(
        tmp_path,
        FnPolicyModuleList,
        0,
        r'def _train_step\([^)]*\):\n([\s\S]*?)\ndef _infer_step',
    )
    assert len(re.findall(
        r'executor\.backward_weight\([^\n]+\)\n'
        r'\s+nnscaler\.runtime\.function\.call_hook\(tests\.test_policies\.segment_mirror_post_hook, [^\n]+\)\n'
        r'\s+del ',
        train_step,
    )) == 2

    # rank0 generated code should look like:

    # def _train_step(model, dataloader_69):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         model.zero_grad()
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_47 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_47.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_pre_hook, model, 'stage0', (x_47, ), {})
    #         dropout_58 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_47, ), requires_grad=True)
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_post_hook, model, 'stage0', (x_47, ), {}, dropout_58)

    #     del x_47

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         dropout_58.record_stream(torch.cuda.current_stream())
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_58, ), requires_grad=False)

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_251 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_251.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_pre_hook, model, 'stage0', (x_251, ), {})
    #         dropout_256 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_251, ), requires_grad=True)
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_post_hook, model, 'stage0', (x_251, ), {}, dropout_256)

    #     del x_251

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         dropout_256.record_stream(torch.cuda.current_stream())
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_256, ), requires_grad=False)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_79 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = True

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_58.record_stream(torch.cuda.current_stream())
    #         gdropout_79.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_pre_hook, model, 'stage0_mirror', ((), (dropout_58, ), (gdropout_79, )), {})
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_58, ), (gdropout_79, ))
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_post_hook, model, 'stage0_mirror', ((), (dropout_58, ), (gdropout_79, )), {}, _)

    #     del dropout_58, gdropout_79

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_257 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_256.record_stream(torch.cuda.current_stream())
    #         gdropout_257.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_pre_hook, model, 'stage0_mirror', ((), (dropout_256, ), (gdropout_257, )), {})
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_256, ), (gdropout_257, ))
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_post_hook, model, 'stage0_mirror', ((), (dropout_256, ), (gdropout_257, )), {}, _)

    #     del dropout_256, gdropout_257

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_48 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_275 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         _ = nnscaler.runtime.executor.aexecute(model.reducer462, *(), requires_grad=False)

    #     return sum_1_48, sum_1_275

    # rank1 generated code should look like:
    # def _train_step(model, dataloader_69):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         model.zero_grad()
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_47 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_47.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_pre_hook, model, 'stage0', (x_47, ), {})
    #         dropout_58 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_47, ), requires_grad=True)
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_post_hook, model, 'stage0', (x_47, ), {}, dropout_58)

    #     del x_47

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         dropout_58.record_stream(torch.cuda.current_stream())
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_58, ), requires_grad=False)

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_251 = next(*(dataloader_69, ))
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         x_251.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_pre_hook, model, 'stage0', (x_251, ), {})
    #         dropout_256 = nnscaler.runtime.executor.fexecute('segment78', model.segment78, *(x_251, ), requires_grad=True)
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_post_hook, model, 'stage0', (x_251, ), {}, dropout_256)

    #     del x_251

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         dropout_256.record_stream(torch.cuda.current_stream())
    #         _ = nnscaler.runtime.executor.aexecute(model.adapter192, *(dropout_256, ), requires_grad=False)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_79 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = True

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_58.record_stream(torch.cuda.current_stream())
    #         gdropout_79.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_pre_hook, model, 'stage0_mirror', ((), (dropout_58, ), (gdropout_79, )), {})
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_58, ), (gdropout_79, ))
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_post_hook, model, 'stage0_mirror', ((), (dropout_58, ), (gdropout_79, )), {}, _)

    #     del dropout_58, gdropout_79

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         gdropout_257 = nnscaler.runtime.executor.aexecute(model.adapter203, *(), requires_grad=False)

    #     nnscaler.flags.RuntimeFlag.skip_reducer = False

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm'))
    #         dropout_256.record_stream(torch.cuda.current_stream())
    #         gdropout_257.record_stream(torch.cuda.current_stream())
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_pre_hook, model, 'stage0_mirror', ((), (dropout_256, ), (gdropout_257, )), {})
    #         _ = nnscaler.runtime.executor.backward('segment78', (), (dropout_256, ), (gdropout_257, ))
    #         nnscaler.runtime.function.call_hook(tests.test_policies.segment_mirror_post_hook, model, 'stage0_mirror', ((), (dropout_256, ), (gdropout_257, )), {}, _)

    #     del dropout_256, gdropout_257

    #     with torch.cuda.stream(nnscaler.runtime.device.DeviceGroup().get_stream('comm')):
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_48 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         sum_1_275 = nnscaler.runtime.executor.aexecute(model.adapter156, *(), requires_grad=True)
    #         torch.cuda.current_stream().wait_stream(nnscaler.runtime.device.DeviceGroup().get_stream('comp'))
    #         _ = nnscaler.runtime.executor.aexecute(model.reducer463, *(), requires_grad=False)

    #     return sum_1_48, sum_1_275


class FnPolicyModuleSharedWeight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_input_projection = torch.nn.Linear(4, 4, bias=False)
        self.input_projection = torch.nn.Linear(4, 4, bias=False)
        self.ffn = torch.nn.ModuleList([
            FFNDropout(4, 8),
            FFNDropout(4, 8),
        ])
        self.output_projection = torch.nn.Linear(4, 4, bias=False)
        self.output_projection.weight = self.input_projection.weight  # share weight

    def forward(self, x):
        x = self.pre_input_projection(x)
        x = self.input_projection(x)
        for ffn in self.ffn:
            x = ffn(x)
        x = self.output_projection(x)
        return torch.sum(x) # make sure output is scalar loss (required by pipeline parallelism)


@replace_all_device_with('cpu')
def test_codegen_fn_pipeline_shared_weight(tmp_path):
    parallelize(
        FnPolicyModuleSharedWeight(),
        {'x': torch.randn(4, 4)},
        # 'pp',
        megatron_ffn_policy_list,
        ComputeConfig(4, 4, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                'pipeline_size': 2,
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )
    for rank in range(2):
        # the input projection is multiref'ed
        assert _gencode_contains(tmp_path, FnPolicyModuleSharedWeight, rank, r'nnscaler.runtime.function.multiref\(self.input_projection')
        # pre_input_projection is not multiref'ed since it's not shared
        assert not _gencode_contains(tmp_path, FnPolicyModuleSharedWeight, rank, r'nnscaler.runtime.function.multiref\(self.pre_input_projection')

    for rank in range(2, 4):
        # receive shared weight projection via identity
        assert _gencode_contains(tmp_path, FnPolicyModuleSharedWeight, rank, r'nnscaler.runtime.function.identity\(input_projection')

    # Generated code of rank 0 looks like:
    # class GenModel(nnscaler.runtime.module.ParallelModule):
    #     use_scheduler = True
    #     nmicros_per_scheduler_step = 2
    #     rank = 1
    #     world_size = 4

    #     def __init__(self, init_params=True, build_buckets=True, *args, async_op=False, max_bucket_size_bytes=None, zero_use_reduce_scatter=False, **kwargs):
    #         super().__init__()
    #         # communication groups
    #         self.init_group(ranks=[0, 1])
    #         self.init_group(ranks=[2, 3])

    #         self.register_parameter('pre_input_projection_weight_58', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('pre_input_projection_weight_58', 2, True, 'pre_input_projection.weight', (4, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('input_projection_weight_55', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('input_projection_weight_55', 3, True, 'input_projection.weight', (4, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_0_gate_proj_weight_189', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_gate_proj_weight_189', 7, True, 'ffn.0.gate_proj.weight', (8, 4), (slice(4, 8, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_0_up_proj_weight_203', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_up_proj_weight_203', 13, True, 'ffn.0.up_proj.weight', (8, 4), (slice(4, 8, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_0_down_proj_weight_217', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_0_down_proj_weight_217', 19, True, 'ffn.0.down_proj.weight', (4, 8), (slice(0, 4, None), slice(4, 8, None)), 1)
    #         self._post_init(init_params, build_buckets)

    #     def segment83(self, x_53):
    #         File "/data/weijiangxu/nnscaler/tests/test_policies.py", line 442, in forward,  x = self.pre_input_projection(x)
    #         linear_59 = torch.nn.functional.linear(x_56, self.pre_input_projection_weight_58, bias=None)
    #         del x_56

    #         # shared param
    #         input_projection_weight_173, input_projection_weight_174 = nnscaler.runtime.function.multiref(self.input_projection_weight_55, times=2)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 441, in forward,  x = self.input_projection(x)
    #         linear_56 = torch.nn.functional.linear(linear_59, input_projection_weight_173, bias=None)
    #         del x_53, input_projection_weight_173
    #         linear_56 = nnscaler.runtime.adapter.nn.identity_allreduce(linear_56, ranks=[0, 1])

    #         def recompute(linear_56):
    #             # created at IRAdapterGener:local_consumer_multiref
    #             linear_278, linear_282 = nnscaler.runtime.function.multiref(linear_56, times=2)
    #             del linear_56
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_1_191 = torch.nn.functional.linear(linear_278, self.ffn_0_gate_proj_weight_189, bias=None)
    #             del linear_278
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             tanh_199 = torch.tanh(linear_1_191)
    #             del linear_1_191
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_2_205 = torch.nn.functional.linear(linear_282, self.ffn_0_up_proj_weight_203, bias=None)
    #             del linear_282
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             mul_213 = torch.mul(tanh_199, linear_2_205)
    #             del tanh_199, linear_2_205
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_3_219 = torch.nn.functional.linear(mul_213, self.ffn_0_down_proj_weight_217, bias=None)
    #             del mul_213
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             ffn_0_dropout_training_23 = self.training
    #             linear_3_64 = nnscaler.runtime.adapter.nn.allreduce_identity(linear_3_219, ranks=[0, 1])
    #             del linear_3_219
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             dropout_65 = torch.nn.functional.dropout(linear_3_64, p=0.1, training=ffn_0_dropout_training_23, inplace=False)
    #             del linear_3_64
    #             return dropout_65

    #         dropout_65 = nnscaler.runtime.function.checkpoint(recompute, linear_56)
    #         return dropout_65, input_projection_weight_174

    #     def adapter190(self, input_projection_weight_174):
    #         input_projection_weight_257 = nnscaler.runtime.adapter.chunk(input_projection_weight_174, dim=1, ranks=[0, 1])
    #         _ = nnscaler.runtime.adapter.move(input_projection_weight_257, shape=(4, 2), dtype=torch.float32, src=1, dst=3)
    #         return

    #     def adapter234(self, dropout_65):
    #         dropout_265 = nnscaler.runtime.adapter.chunk(dropout_65, dim=1, ranks=[0, 1])
    #         _ = nnscaler.runtime.adapter.move(dropout_265, shape=(4, 2), dtype=torch.float32, src=1, dst=3)
    #         return

    #     def adapter245(self):
    #         gdropout_267 = nnscaler.runtime.adapter.move((), shape=(4, 2), dtype=torch.float32, src=3, dst=1)
    #         gdropout_92 = nnscaler.runtime.adapter.all_gather(gdropout_267, dim=1, ranks=[0, 1])
    #         return gdropout_92

    #     def adapter201(self):
    #         ginput_projection_weight_263 = nnscaler.runtime.adapter.move((), shape=(4, 2), dtype=torch.float32, src=3, dst=1)
    #         ginput_projection_weight_177 = nnscaler.runtime.adapter.all_gather(ginput_projection_weight_263, dim=1, ranks=[0, 1])
    #         return ginput_projection_weight_177

    #     def adapter214(self):
    #         sum_1_54 = nnscaler.runtime.adapter.move((), shape=(), dtype=torch.float32, src=3, dst=1)
    #         return sum_1_54

    #     def _forward_impl(self, *args, **kwargs):
    #         raise NotImplementedError("Code of forward is not generated. You should use module.train_step/module.infer_step instead.")

    # ########## Generated Schedule Code ###########
    # import torch
    # import nnscaler

    # def _train_step(model, dataloader_76):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False
    #     model.zero_grad()
    #     x_53 = next(*(dataloader_76, ))
    #     dropout_65, input_projection_weight_174 = nnscaler.runtime.executor.fexecute('segment83', model.segment83, *(x_53, ), requires_grad=True)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter190, *(input_projection_weight_174, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter234, *(dropout_65, ), requires_grad=False)
    #     x_302 = next(*(dataloader_76, ))
    #     dropout_310, input_projection_weight_314 = nnscaler.runtime.executor.fexecute('segment83', model.segment83, *(x_302, ), requires_grad=True)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter190, *(input_projection_weight_314, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter234, *(dropout_310, ), requires_grad=False)
    #     gdropout_92 = nnscaler.runtime.executor.aexecute(model.adapter245, *(), requires_grad=False)
    #     ginput_projection_weight_177 = nnscaler.runtime.executor.aexecute(model.adapter201, *(), requires_grad=False)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = True
    #     gx_78 = nnscaler.runtime.executor.backward('segment83', (x_53, ), (dropout_65, input_projection_weight_174, ), (gdropout_92, ginput_projection_weight_177, ))
    #     del x_53, dropout_65, input_projection_weight_174, gdropout_92, ginput_projection_weight_177, gx_78
    #     gdropout_311 = nnscaler.runtime.executor.aexecute(model.adapter245, *(), requires_grad=False)
    #     ginput_projection_weight_315 = nnscaler.runtime.executor.aexecute(model.adapter201, *(), requires_grad=False)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = False
    #     gx_303 = nnscaler.runtime.executor.backward('segment83', (x_302, ), (dropout_310, input_projection_weight_314, ), (gdropout_311, ginput_projection_weight_315, ))
    #     del x_302, dropout_310, input_projection_weight_314, gdropout_311, ginput_projection_weight_315, gx_303
    #     sum_1_54 = nnscaler.runtime.executor.aexecute(model.adapter214, *(), requires_grad=True)
    #     sum_1_349 = nnscaler.runtime.executor.aexecute(model.adapter214, *(), requires_grad=True)
    #     return sum_1_54, sum_1_349

    # def _infer_step(model, dataloader_76):
    #     _ = None
    #     x_53 = next(*(dataloader_76, ))
    #     dropout_65, input_projection_weight_174 = nnscaler.runtime.executor.fexecute('segment83', model.segment83, *(x_53, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter190, *(input_projection_weight_174, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter234, *(dropout_65, ), requires_grad=False)
    #     x_302 = next(*(dataloader_76, ))
    #     dropout_310, input_projection_weight_314 = nnscaler.runtime.executor.fexecute('segment83', model.segment83, *(x_302, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter190, *(input_projection_weight_314, ), requires_grad=False)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter234, *(dropout_310, ), requires_grad=False)
    #     sum_1_54 = nnscaler.runtime.executor.aexecute(model.adapter214, *(), requires_grad=False)
    #     sum_1_349 = nnscaler.runtime.executor.aexecute(model.adapter214, *(), requires_grad=False)
    #     return sum_1_54, sum_1_349

    # Generated code of rank 2 looks like:

    # class GenModel(nnscaler.runtime.module.ParallelModule):
    #     use_scheduler = True
    #     nmicros_per_scheduler_step = 2
    #     rank = 2
    #     world_size = 4

    #     def __init__(self, init_params=True, build_buckets=True, *args, async_op=False, max_bucket_size_bytes=None, zero_use_reduce_scatter=False, **kwargs):
    #         super().__init__()
    #         # communication groups
    #         self.init_group(ranks=[0, 1])
    #         self.init_group(ranks=[2, 3])

    #         self.register_parameter('ffn_1_gate_proj_weight_222', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_1_gate_proj_weight_222', 26, True, 'ffn.1.gate_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_1_up_proj_weight_236', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_1_up_proj_weight_236', 32, True, 'ffn.1.up_proj.weight', (8, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self.register_parameter('ffn_1_down_proj_weight_250', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #         self.add_full_map('ffn_1_down_proj_weight_250', 38, True, 'ffn.1.down_proj.weight', (4, 8), (slice(0, 4, None), slice(0, 4, None)), 1)

    #         self._post_init(init_params, build_buckets)

    #     def adapter190(self):
    #         input_projection_weight_256 = nnscaler.runtime.adapter.move((), shape=(4, 2), dtype=torch.float32, src=0, dst=2)
    #         input_projection_weight_174 = nnscaler.runtime.adapter.all_gather(input_projection_weight_256, dim=1, ranks=[2, 3])
    #         return input_projection_weight_174

    #     def adapter234(self):
    #         dropout_264 = nnscaler.runtime.adapter.move((), shape=(4, 2), dtype=torch.float32, src=0, dst=2)
    #         dropout_65 = nnscaler.runtime.adapter.all_gather(dropout_264, dim=1, ranks=[2, 3])
    #         return dropout_65

    #     def segment93(self, dropout_65, input_projection_weight_174):
    #         input_projection_weight_184 = nnscaler.runtime.function.identity(input_projection_weight_174)
    #         del input_projection_weight_174
    #         dropout_180 = nnscaler.runtime.function.identity(dropout_65)
    #         del dropout_65
    #         dropout_180 = nnscaler.runtime.adapter.nn.identity_allreduce(dropout_180, ranks=[2, 3])

    #         def recompute(dropout_180):
    #             # created at IRAdapterGener:local_consumer_multiref
    #             dropout_286, dropout_290 = nnscaler.runtime.function.multiref(dropout_180, times=2)
    #             del dropout_180
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_4_224 = torch.nn.functional.linear(dropout_286, self.ffn_1_gate_proj_weight_222, bias=None)
    #             del dropout_286
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             tanh_1_232 = torch.tanh(linear_4_224)
    #             del linear_4_224
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_5_238 = torch.nn.functional.linear(dropout_290, self.ffn_1_up_proj_weight_236, bias=None)
    #             del dropout_290
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             mul_1_246 = torch.mul(tanh_1_232, linear_5_238)
    #             del tanh_1_232, linear_5_238
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 230, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #             linear_6_252 = torch.nn.functional.linear(mul_1_246, self.ffn_1_down_proj_weight_250, bias=None)
    #             del mul_1_246
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             ffn_1_dropout_training_42 = self.training
    #             linear_6_73 = nnscaler.runtime.adapter.nn.allreduce_identity(linear_6_252, ranks=[2, 3])
    #             del linear_6_252
    #             # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 231, in forward,  return self.dropout(down_proj)
    #             dropout_1_74 = torch.nn.functional.dropout(linear_6_73, p=0.1, training=ffn_1_dropout_training_42, inplace=False)
    #             del linear_6_73
    #             return dropout_1_74

    #         dropout_1_74 = nnscaler.runtime.function.checkpoint(recompute, dropout_180)
    #         del dropout_180
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 444, in forward,  x = self.output_projection(x)
    #         linear_7_75 = torch.nn.functional.linear(dropout_1_74, input_projection_weight_184, bias=None)
    #         del input_projection_weight_184, dropout_1_74
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 445, in forward,  return torch.sum(x) # make sure output is scalar loss (required by pipeline parallelism)
    #         sum_1_54 = torch.sum(linear_7_75)
    #         del linear_7_75
    #         return sum_1_54

    #     def adapter245(self, gdropout_92):
    #         gdropout_266 = nnscaler.runtime.adapter.chunk(gdropout_92, dim=1, ranks=[2, 3])
    #         _ = nnscaler.runtime.adapter.move(gdropout_266, shape=(4, 2), dtype=torch.float32, src=2, dst=0)
    #         return

    #     def adapter201(self, ginput_projection_weight_177):
    #         ginput_projection_weight_262 = nnscaler.runtime.adapter.chunk(ginput_projection_weight_177, dim=1, ranks=[2, 3])
    #         _ = nnscaler.runtime.adapter.move(ginput_projection_weight_262, shape=(4, 2), dtype=torch.float32, src=2, dst=0)
    #         return

    #     def adapter214(self, sum_1_54):
    #         _ = nnscaler.runtime.adapter.move(sum_1_54, shape=(), dtype=torch.float32, src=2, dst=0)
    #         return sum_1_54

    #     def _forward_impl(self, *args, **kwargs):
    #         raise NotImplementedError("Code of forward is not generated. You should use module.train_step/module.infer_step instead.")

    # ########## Generated Schedule Code ###########
    # import torch
    # import nnscaler

    # def _train_step(model, dataloader_76):
    #     _ = None
    #     nnscaler.flags.RuntimeFlag.skip_zero_grad = False
    #     model.zero_grad()
    #     input_projection_weight_174 = nnscaler.runtime.executor.aexecute(model.adapter190, *(), requires_grad=True)
    #     dropout_65 = nnscaler.runtime.executor.aexecute(model.adapter234, *(), requires_grad=True)
    #     sum_1_54 = nnscaler.runtime.executor.fexecute('segment93', model.segment93, *(dropout_65, input_projection_weight_174, ), requires_grad=True)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = True
    #     gdropout_92, ginput_projection_weight_177 = nnscaler.runtime.executor.backward('segment93', (dropout_65, input_projection_weight_174, ), (sum_1_54, ), (None, ))
    #     sum_1_54 = sum_1_54.detach()
    #     input_projection_weight_314 = nnscaler.runtime.executor.aexecute(model.adapter190, *(), requires_grad=True)
    #     dropout_310 = nnscaler.runtime.executor.aexecute(model.adapter234, *(), requires_grad=True)
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter245, *(gdropout_92, ), requires_grad=False)
    #     del dropout_65, gdropout_92
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter201, *(ginput_projection_weight_177, ), requires_grad=False)
    #     del input_projection_weight_174, ginput_projection_weight_177
    #     sum_1_349 = nnscaler.runtime.executor.fexecute('segment93', model.segment93, *(dropout_310, input_projection_weight_314, ), requires_grad=True)
    #     nnscaler.flags.RuntimeFlag.skip_reducer = False
    #     gdropout_311, ginput_projection_weight_315 = nnscaler.runtime.executor.backward('segment93', (dropout_310, input_projection_weight_314, ), (sum_1_349, ), (None, ))
    #     sum_1_349 = sum_1_349.detach()
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter245, *(gdropout_311, ), requires_grad=False)
    #     del dropout_310, gdropout_311
    #     _ = nnscaler.runtime.executor.aexecute(model.adapter201, *(ginput_projection_weight_315, ), requires_grad=False)
    #     del input_projection_weight_314, ginput_projection_weight_315
    #     x_302 = next(*(dataloader_76, ))
    #     del x_302
    #     x_53 = next(*(dataloader_76, ))
    #     del x_53
    #     sum_1_54 = nnscaler.runtime.executor.aexecute(model.adapter214, *(sum_1_54, ), requires_grad=True)
    #     sum_1_349 = nnscaler.runtime.executor.aexecute(model.adapter214, *(sum_1_349, ), requires_grad=True)
    #     return sum_1_54, sum_1_349

    # def _infer_step(model, dataloader_76):
    #     _ = None
    #     input_projection_weight_174 = nnscaler.runtime.executor.aexecute(model.adapter190, *(), requires_grad=False)
    #     dropout_65 = nnscaler.runtime.executor.aexecute(model.adapter234, *(), requires_grad=False)
    #     sum_1_54 = nnscaler.runtime.executor.fexecute('segment93', model.segment93, *(dropout_65, input_projection_weight_174, ), requires_grad=False)
    #     input_projection_weight_314 = nnscaler.runtime.executor.aexecute(model.adapter190, *(), requires_grad=False)
    #     dropout_310 = nnscaler.runtime.executor.aexecute(model.adapter234, *(), requires_grad=False)
    #     sum_1_349 = nnscaler.runtime.executor.fexecute('segment93', model.segment93, *(dropout_310, input_projection_weight_314, ), requires_grad=False)
    #     x_302 = next(*(dataloader_76, ))
    #     del x_302
    #     x_53 = next(*(dataloader_76, ))
    #     del x_53
    #     sum_1_54 = nnscaler.runtime.executor.aexecute(model.adapter214, *(sum_1_54, ), requires_grad=False)
    #     sum_1_349 = nnscaler.runtime.executor.aexecute(model.adapter214, *(sum_1_349, ), requires_grad=False)
    #     return sum_1_54, sum_1_349


class FnPolicySharedWeightModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = torch.nn.Linear(4, 4, bias=False)
        self.output_projection = torch.nn.Linear(4, 4, bias=False)
        self.output_projection.weight = self.input_projection.weight  # share weight

    def forward(self, x):
        x = self.input_projection(x)
        x = self.output_projection(x)
        return x


def shared_weight_different_partition_policy(graph, cfg):
    from nnscaler.policies import OpPlan, OpPartition, get_called_self_module_name

    for node in get_pas_ops(graph):
        module_called = get_called_self_module_name(node.call_expr)

        if node.fn == torch.nn.functional.linear and module_called == 'output_projection':
            # input_projection.weight is used two times with different partition
            # x = self.input_projection(x) --> no partition
            # x = self.output_projection(x) --> partition dim=1
            yield OpPlan(node, partition=OpPartition(input=1, dim=1))


@replace_all_device_with('cpu')
def test_codegen_fn_shared_weight(tmp_path):
    parallelize(
        FnPolicySharedWeightModule(),
        {'x': torch.randn(4, 4)},
        # 'pp',
        shared_weight_different_partition_policy,
        ComputeConfig(2, 4),
        gen_savedir=tmp_path,
        load_module=False
    )

    for rank in range(4):
        module_class = _load_parallel_module_class(FnPolicySharedWeightModule, gen_savedir=tmp_path, rank=rank)

        fullmap = {m.orig_name: m for m in module_class.attr_meta_maps[rank].values()}
        # the input projection is multiref'ed
        assert _gencode_contains(tmp_path, FnPolicySharedWeightModule, rank, r'nnscaler.runtime.function.multiref\(self.input_projection')
        # input_projection.weight will not be splitted
        # because it is multiref'ed
        assert fullmap['input_projection.weight'].shape == (4, 4) and fullmap['input_projection.weight'].sub_shape == (4, 4)

    # Generated code of rank 0 looks like:
    # def __init__(self, init_params=True, build_buckets=True, *args, async_op=False, max_bucket_size_bytes=None, zero_use_reduce_scatter=False, **kwargs):
    #     super().__init__()
    #     # communication groups
    #     self.init_group(ranks=[0, 2])
    #     self.init_group(ranks=[1, 3])
    #     self.init_group(ranks=[0, 1])
    #     self.init_group(ranks=[2, 3])

    #     self.register_parameter('input_projection_weight_15', torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32)))
    #     self.add_full_map('input_projection_weight_15', 3, True, 'input_projection.weight', (4, 4), (slice(0, 4, None), slice(0, 4, None)), 1)

    #     self.wreducer80 = nnscaler.runtime.adapter.Reducer(ranks=[0, 2], reduce_op='sum', async_op=async_op, zero=False, max_bucket_size_bytes=max_bucket_size_bytes, zero_use_reduce_scatter=zero_use_reduce_scatter, zero_ngroups=1)
    #     self.wreducer80.add_param(self.input_projection_weight_15)
    #     self.add_reducer(self.wreducer80)

    #     self._post_init(init_params, build_buckets)

    # def segment76(self, x_13):
    #     # shared param
    #     input_projection_weight_32, input_projection_weight_33 = nnscaler.runtime.function.multiref(self.input_projection_weight_15, times=2)
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 763, in forward,  x = self.input_projection(x)
    #     linear_16 = torch.nn.functional.linear(x_13, input_projection_weight_32, bias=None)
    #     del x_13, input_projection_weight_32
    #     linear_22 = nnscaler.runtime.adapter.nn.split_allgather(linear_16, dim=1, ranks=[0, 1])
    #     del linear_16
    #     input_projection_weight_37 = nnscaler.runtime.adapter.nn.split_allgather(input_projection_weight_33, dim=1, ranks=[0, 1])
    #     del input_projection_weight_33
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 764, in forward,  x = self.output_projection(x)
    #     linear_1_26 = torch.nn.functional.linear(linear_22, input_projection_weight_37, bias=None)
    #     del linear_22, input_projection_weight_37
    #     linear_1_14 = nnscaler.runtime.adapter.nn.allreduce_identity(linear_1_26, ranks=[0, 1])
    #     del linear_1_26
    #     return linear_1_14


class FnPolicyModuleList2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = torch.nn.ModuleList([
            FFNDropout(4, 8),
            FFNDropout(4, 8),
            FFNDropout(4, 8),
            FFNDropout(4, 8),
        ])

    def forward(self, x):
        x = x * 2
        for ffn in self.ffn:
            x = ffn(x)
        x = x + 3
        return torch.sum(x) # make sure output is scalar loss (required by pipeline parallelism)


@replace_all_device_with('cpu')
def test_codegen_fn_pipeline2(tmp_path):
    parallelize(
        FnPolicyModuleList2(),
        {'x': torch.randn(4, 4)},
        # 'pp',
        megatron_ffn_policy_list,
        ComputeConfig(4, 4, use_end2end=True,
            pas_config={
                'pipeline_nmicros': 2,
                # 4 stages, with pp=2
                'pipeline_size': 2,
                'pipeline_scheduler': '1f1b_interleaved',
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )
    # should successfully generate code without error
    assert True


class FnPolicyRepeatedInputModule(torch.nn.Module):
    def __init__(self, grad_input):
        super().__init__()
        self.grad_input = grad_input
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(4, 4, bias=False) for _ in range(4)
        ])

    def forward(self, x):
        x = x + 1
        first = self.layers[0](x)
        hidden = self.layers[1](first)
        hidden = self.layers[2](hidden)
        hidden = self.layers[3](hidden)
        repeated = first if self.grad_input else x
        # Both uses cross from stage 0 to stage 3, without any auxiliary outputs.
        return (hidden + (repeated + repeated)).square().sum()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('grad_input', [False, True])
@pytest.mark.xfail(
    strict=True, raises=RuntimeError,
    reason='staging only replaces the first occurrence of repeated cross-stage inputs',
)
def test_codegen_fn_pipeline_repeated_input(tmp_path, grad_input):
    from nnscaler.policies import OpPlan, OpPartition, get_layer_index

    def policy(graph, cfg):
        stage_id = 0
        for node in get_pas_ops(graph):
            partition = None
            if torch.nn.Linear in node.module_class_chain:
                stage_id = get_layer_index(node.fqn)
                partition = OpPartition(input=0, dim=0)
            yield OpPlan(node, stage_id=stage_id, partition=partition)

    parallelize(
        FnPolicyRepeatedInputModule(grad_input),
        {'x': torch.randn(4, 4)},
        policy,
        ComputeConfig(4, 4, use_end2end=True, pas_config={
            'pipeline_size': 2,
            'pipeline_nmicros': 4,
            'pipeline_scheduler': '1f1b_interleaved',
        }),
        gen_savedir=tmp_path,
        load_module=False,
    )


class HookModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        a, b = x.size()[:2]
        r = torch.randn(a * 2, b)
        r = r.chunk(2, dim=0)[0]
        return self.linear(x) + r



def hello(module, meta, *args, **kwargs):
    print(f'hello: {meta}')


def policy_hook(graph, cfg):
    from nnscaler.policies import OpPlan, OpPartition
    # add hook to all ops
    def _hook(op_plan: OpPlan):
        op_plan.pre_hook = hello
        op_plan.post_hook = hello
        op_plan.hook_meta = op_plan.op.name
        return op_plan

    for node in get_pas_ops(graph):
        if node.fn == torch.nn.functional.linear:
            yield _hook(OpPlan(node, partition=OpPartition(input=1, dim=0)))
        else:
            yield _hook(OpPlan(node))


@replace_all_device_with('cpu')
def test_codegen_fn_with_hook(tmp_path):
    parallelize(
        HookModule(),
        {'x': torch.randn(4, 4)},
        policy_hook,
        ComputeConfig(2, 4),
        gen_savedir=tmp_path,
        load_module=False
    )
    # should successfully generate code without error
    # and hooks are inserted
    for rank in range(4):
        assert _gencode_contains(tmp_path, HookModule, rank, r'call_hook\(tests\.test_policies\.hello, self,')

    # Generated code of rank 0 looks like:
    # def segment64(self, x_32):
    #     x_32 = nnscaler.runtime.adapter.nn.identity_allreduce(x_32, ranks=[0, 1])
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 883, in forward,  a, b = x.size()[:2]
    #     tests.test_policies.hello(self, 'size', (x_32, ), dict())
    #     im_output_63 = torch.Tensor.size(x_32)
    #     tests.test_policies.hello(self, 'size', (x_32, ), dict(), im_output_63)
    #     size_26 = im_output_63[0]
    #     size_27 = im_output_63[1]
    #     del im_output_63
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 884, in forward,  r = torch.randn(a * 2, b)
    #     tests.test_policies.hello(self, 'mul', (size_26, 2), dict())
    #     mul_28 = _operator.mul(size_26, 2)
    #     tests.test_policies.hello(self, 'mul', (size_26, 2), dict(), mul_28)
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 884, in forward,  r = torch.randn(a * 2, b)
    #     tests.test_policies.hello(self, 'randn', (), dict(size=(mul_28, size_27), requires_grad=False, dtype=torch.float32, pin_memory=False))
    #     randn_34 = nnscaler.runtime.function.randn(size=(mul_28, size_27), requires_grad=False, dtype=torch.float32, pin_memory=False)
    #     tests.test_policies.hello(self, 'randn', (), dict(size=(mul_28, size_27), requires_grad=False, dtype=torch.float32, pin_memory=False), randn_34)
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 885, in forward,  r = r.chunk(2, dim=0)[0]
    #     tests.test_policies.hello(self, 'chunk', (randn_34, ), dict(chunks=2, dim=0))
    #     chunk_35, chunk_36 = torch.chunk(randn_34, chunks=2, dim=0)
    #     tests.test_policies.hello(self, 'chunk', (randn_34, ), dict(chunks=2, dim=0), (chunk_35, chunk_36))
    #     del randn_34, chunk_36
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 886, in forward,  return self.linear(x) + r
    #     tests.test_policies.hello(self, 'linear', (x_32, self.linear_weight_45, self.linear_bias_47), dict())
    #     linear_49 = torch.nn.functional.linear(x_32, self.linear_weight_45, self.linear_bias_47)
    #     tests.test_policies.hello(self, 'linear', (x_32, self.linear_weight_45, self.linear_bias_47), dict(), linear_49)
    #     del x_32
    #     linear_39 = nnscaler.runtime.adapter.nn.allgather_split(linear_49, dim=1, ranks=[0, 1])
    #     del linear_49
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 886, in forward,  return self.linear(x) + r
    #     tests.test_policies.hello(self, 'add', (linear_39, chunk_35), dict(alpha=1))
    #     add_33 = torch.add(linear_39, chunk_35, alpha=1)
    #     tests.test_policies.hello(self, 'add', (linear_39, chunk_35), dict(alpha=1), add_33)
    #     del chunk_35, linear_39
    #     return add_33


def _gencode_unused_args_worker(tempdir):
    init_distributed()
    m_new = parallelize(
        HookModule(),
        {'x': torch.randn(4, 4)},
        policy_hook,
        ComputeConfig(2, 2),
        gen_savedir=tempdir,
        load_module=True
    )
    assert m_new is not None
    m_new(torch.randn(4, 4))
    # should successfully run without error
    assert True


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason='lack of gpu devices')
def test_run_codegen_fn_with_hook():
    """
    Verify the generated code can run correctly.
    """
    with tempfile.TemporaryDirectory() as tempdir:
        launch_torchrun(2, _gencode_unused_args_worker, tempdir)


@replace_all_device_with('cpu')
def test_codegen_fsdp(tmp_path):
    parallelize(
        FnPolicyModuleList(),
        {'x': torch.randn(4, 4)},
        'fsdp',
        ComputeConfig(
            1, 2,
            use_end2end=True,
            use_zero=3,
            pas_config={
                'recomputes': [FFNDropout],
            }
        ),
        gen_savedir=tmp_path,
        load_module=False
    )
    # code should look like:
    # def segment105_impl(self, x_49):
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 239, in forward,  x = x * 2
    #     mul_51 = torch.mul(x_49, 2)
    #     del x_49

    #     def recompute(mul_51):
    #         # created at IRAdapterGener:local_consumer_multiref
    #         mul_100, mul_104 = nnscaler.runtime.function.multiref(mul_51, times=2)
    #         del mul_51
    #         self.prefetch_param(self.ffn_0_gate_proj_weight_52)
    #         mul_100 = self.backward_postevict_param(mul_100, self.ffn_0_gate_proj_weight_52, 1)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_53 = torch.nn.functional.linear(mul_100, self.ffn_0_gate_proj_weight_52, bias=None)
    #         self.postevict_param(self.ffn_0_gate_proj_weight_52)
    #         linear_53 = self.backward_prefetch_param(linear_53, self.ffn_0_gate_proj_weight_52, 1)
    #         del mul_100
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         tanh_54 = torch.tanh(linear_53)
    #         del linear_53
    #         self.prefetch_param(self.ffn_0_up_proj_weight_55)
    #         mul_104 = self.backward_postevict_param(mul_104, self.ffn_0_up_proj_weight_55, 3)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_1_56 = torch.nn.functional.linear(mul_104, self.ffn_0_up_proj_weight_55, bias=None)
    #         self.postevict_param(self.ffn_0_up_proj_weight_55)
    #         linear_1_56 = self.backward_prefetch_param(linear_1_56, self.ffn_0_up_proj_weight_55, 3)
    #         del mul_104
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         mul_1_57 = torch.mul(tanh_54, linear_1_56)
    #         del tanh_54, linear_1_56
    #         self.prefetch_param(self.ffn_0_down_proj_weight_58)
    #         mul_1_57 = self.backward_postevict_param(mul_1_57, self.ffn_0_down_proj_weight_58, 5)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_2_59 = torch.nn.functional.linear(mul_1_57, self.ffn_0_down_proj_weight_58, bias=None)
    #         self.postevict_param(self.ffn_0_down_proj_weight_58)
    #         linear_2_59 = self.backward_prefetch_param(linear_2_59, self.ffn_0_down_proj_weight_58, 5)
    #         del mul_1_57
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 227, in forward,  return self.dropout(down_proj)
    #         ffn_0_dropout_training_21 = self.training
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 227, in forward,  return self.dropout(down_proj)
    #         dropout_60 = torch.nn.functional.dropout(linear_2_59, p=0.1, training=ffn_0_dropout_training_21, inplace=False)
    #         del linear_2_59
    #         return dropout_60

    #     dropout_60 = nnscaler.runtime.function.checkpoint(recompute, mul_51)
    #     del mul_51

    #     def recompute(dropout_60):
    #         # created at IRAdapterGener:local_consumer_multiref
    #         dropout_108, dropout_112 = nnscaler.runtime.function.multiref(dropout_60, times=2)
    #         del dropout_60
    #         self.prefetch_param(self.ffn_1_gate_proj_weight_61)
    #         dropout_108 = self.backward_postevict_param(dropout_108, self.ffn_1_gate_proj_weight_61, 1)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_3_62 = torch.nn.functional.linear(dropout_108, self.ffn_1_gate_proj_weight_61, bias=None)
    #         self.postevict_param(self.ffn_1_gate_proj_weight_61)
    #         linear_3_62 = self.backward_prefetch_param(linear_3_62, self.ffn_1_gate_proj_weight_61, 1)
    #         del dropout_108
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         tanh_1_63 = torch.tanh(linear_3_62)
    #         del linear_3_62
    #         self.prefetch_param(self.ffn_1_up_proj_weight_64)
    #         dropout_112 = self.backward_postevict_param(dropout_112, self.ffn_1_up_proj_weight_64, 3)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_4_65 = torch.nn.functional.linear(dropout_112, self.ffn_1_up_proj_weight_64, bias=None)
    #         self.postevict_param(self.ffn_1_up_proj_weight_64)
    #         linear_4_65 = self.backward_prefetch_param(linear_4_65, self.ffn_1_up_proj_weight_64, 3)
    #         del dropout_112
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         mul_2_66 = torch.mul(tanh_1_63, linear_4_65)
    #         del tanh_1_63, linear_4_65
    #         self.prefetch_param(self.ffn_1_down_proj_weight_67)
    #         mul_2_66 = self.backward_postevict_param(mul_2_66, self.ffn_1_down_proj_weight_67, 5)
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 226, in forward,  down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    #         linear_5_68 = torch.nn.functional.linear(mul_2_66, self.ffn_1_down_proj_weight_67, bias=None)
    #         self.postevict_param(self.ffn_1_down_proj_weight_67)
    #         linear_5_68 = self.backward_prefetch_param(linear_5_68, self.ffn_1_down_proj_weight_67, 5)
    #         del mul_2_66
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 227, in forward,  return self.dropout(down_proj)
    #         ffn_1_dropout_training_40 = self.training
    #         # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 227, in forward,  return self.dropout(down_proj)
    #         dropout_1_69 = torch.nn.functional.dropout(linear_5_68, p=0.1, training=ffn_1_dropout_training_40, inplace=False)
    #         del linear_5_68
    #         return dropout_1_69

    #     dropout_1_69 = nnscaler.runtime.function.checkpoint(recompute, dropout_60)
    #     del dropout_60
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 242, in forward,  x = x + 3
    #     add_70 = torch.add(dropout_1_69, 3, alpha=1)
    #     del dropout_1_69
    #     # File "/home/weijiangxu/MagicCube/tests/test_policies.py", line 243, in forward,  return torch.sum(x) # make sure output is scalar loss (required by pipeline parallelism)
    #     sum_1_50 = torch.sum(add_70)
    #     del add_70
    #     return sum_1_50

    # def segment105(self, x_49):
    #     with self.save_params_hooks():
    #         return self.segment105_impl(x_49)
    assert True


class InterleavedPolicyModule(FnPolicyModuleList):
    def __init__(self):
        super().__init__(ffn_layers=4)


@replace_all_device_with('cpu')
def test_fn_rejects_invalid_stage_grouping_before_partitioning(tmp_path, mocker):
    from nnscaler.algorithm.ops.dimops import DimSplitEinops
    from nnscaler.graph.parser import convert_model
    from nnscaler.policies import fn
    graph = convert_model(InterleavedPolicyModule(), {'x': torch.randn(4, 4)}, tmp_path)
    cfg = ComputeConfig(6, 6, use_end2end=True, pas_config={
        'pipeline_size': 3, 'pipeline_nmicros': 4,
        'pipeline_scheduler': '1f1b_interleaved',
    })
    instantiate = mocker.spy(DimSplitEinops, 'instantiate')
    with pytest.raises(ValueError, match='nstages 4'):
        fn(graph, cfg, megatron_ffn_policy_list)
    instantiate.assert_not_called()


@replace_all_device_with('cpu')
def test_fn_interleaved_physical_stage_assignment(tmp_path):
    parallelize(
        InterleavedPolicyModule(), {'x': torch.randn(4, 4)},
        megatron_ffn_policy_list,
        ComputeConfig(4, 4, use_end2end=True, pas_config={
            'pipeline_size': 2, 'pipeline_nmicros': 4,
            'pipeline_scheduler': '1f1b_interleaved',
        }),
        gen_savedir=tmp_path, load_module=False,
    )
    for rank in range(4):
        cls = _load_parallel_module_class(InterleavedPolicyModule, gen_savedir=tmp_path, rank=rank)
        names = {meta.orig_name for meta in cls.attr_meta_maps[rank].values()}
        expected_layers = {rank // 2, rank // 2 + 2}
        actual_layers = {int(name.split('.')[1]) for name in names if name.startswith('ffn.')}
        assert actual_layers == expected_layers
        for meta in cls.attr_meta_maps[rank].values():
            if meta.orig_name.endswith('gate_proj.weight'):
                assert meta.sub_shape == (4, 4)  # TP2 within each physical PP group.


@pytest.mark.parametrize('policy_name', ['fn', 'hybrid'])
@pytest.mark.parametrize('settings', [
    {'pipeline_size': 0}, {'pipeline_size': 3},
])
def test_invalid_physical_pipeline_configuration(policy_name, settings):
    from nnscaler.policies import fn, pas_hybrid
    graph = IRGraph([], [], [], 'invalid_pipeline')
    cfg = ComputeConfig(4, 4, use_end2end=True, pas_config={
        'pipeline_nstages': 4, 'pipeline_nmicros': 4, **settings,
    })
    with pytest.raises(ValueError, match='pipeline_size'):
        if policy_name == 'fn':
            fn(graph, cfg, lambda graph, cfg: [])
        else:
            pas_hybrid(graph, cfg)
