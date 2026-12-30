# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from types import SimpleNamespace

import pytest
import torch

from nnscaler.autodist.cube_operator import CubeOperator
from nnscaler.autodist.descs import PartitionConstraint
from nnscaler.autodist.spmd_solver import SPMDSolver
from nnscaler.flags import CompileFlag
from nnscaler.graph.function.dimops import IRDimops
from nnscaler.graph.parser.converter import to_fx_graph, to_ir_graph


class SmallInput(torch.nn.Module):
    def forward(self, x, small):
        return torch.nn.functional.layer_norm(x, (32,)), torch.nn.functional.relu(small)


@pytest.mark.parametrize('allow_replica,axis', [(True, 0), (False, 0), (False, 1)])
def test_explicit_constraint_overrides_small_input_heuristic(tmp_path, monkeypatch, allow_replica, axis):
    monkeypatch.setattr(CompileFlag, 'trace_strategy', 'cpu')
    args = {'x': torch.ones(8, 32), 'small': torch.ones(8, 1)}
    fx = to_fx_graph(SmallInput(), args)
    graph = to_ir_graph(fx, args, attr_savedir=tmp_path, constant_folding=True)
    ops = [CubeOperator(op) for op in graph.nodes() if isinstance(op, IRDimops)]
    op = next(op for op in ops if 'relu' in op.op_name.lower())
    assert not op.has_batch_dim and any('norm' in item.op_name.lower() for item in ops)
    pc = PartitionConstraint(op.op_name, '', [(0, axis)], allow_replica)
    solver = SPMDSolver.__new__(SPMDSolver)
    solver.graph = SimpleNamespace(operator_list=ops)
    solver.non_used_pcs = {pc}
    solver.pcs = {op.op_name: {'': pc}}
    solver.device_num = 2
    solver.mesh_desc = SimpleNamespace(row=1, col=2)
    if not allow_replica and axis == 1:
        with pytest.raises(RuntimeError, match='no valid partition'):
            solver.init_op_partitions()
        return
    solver.init_op_partitions()
    part, = solver._op_partitions[ops.index(op)]
    if allow_replica:
        assert part.partition_dims == (-1,)
    else:
        assert op.dim_id2pos(part.partition_dims[0]) == (0, 0)


class SmallChain(torch.nn.Module):
    def forward(self, x, small, other):
        return torch.nn.functional.layer_norm(x, (32,)), torch.nn.functional.relu(small).squeeze(1), torch.sigmoid(other)


@pytest.mark.parametrize('allow_squeeze', [True, False])
def test_unprune_only_infeasible_following_chain(tmp_path, monkeypatch, caplog, allow_squeeze):
    monkeypatch.setattr(CompileFlag, 'trace_strategy', 'cpu')
    args = {'x': torch.ones(8, 32), 'small': torch.ones(8, 1), 'other': torch.ones(8, 1)}
    graph = to_ir_graph(to_fx_graph(SmallChain(), args), args, attr_savedir=tmp_path, constant_folding=True)
    ops = [CubeOperator(op) for op in graph.nodes() if isinstance(op, IRDimops)]
    relu, squeeze, sigmoid = [next(op for op in ops if k in op.op_name.lower())
                              for k in ('relu', 'squeeze', 'sigmoid')]
    relu.add_consumer(squeeze)
    squeeze.add_producer(relu)
    constraints = [PartitionConstraint(relu.op_name, '', [(0, 0)], False)]
    if not allow_squeeze:
        constraints.append(PartitionConstraint(squeeze.op_name, '', [], True))
    solver = SPMDSolver.__new__(SPMDSolver)
    solver.graph = SimpleNamespace(operator_list=ops, op_num=len(ops), get_op_idx=ops.index)
    solver.pcs = {pc.name: {'': pc} for pc in constraints}
    solver.non_used_pcs = set(constraints)
    solver.device_num = 2
    solver.mesh_desc = SimpleNamespace(row=1, col=2)
    solver.build_cut_ops()
    solver.init_op_partitions()
    old = solver._op_partitions[ops.index(sigmoid)]
    assert old[0].partition_dims == (-1,)
    assert solver._op_partitions[ops.index(squeeze)][0].partition_dims == (-1,)
    if not allow_squeeze:
        with pytest.raises(RuntimeError, match='fail to find valid partition'):
            solver.build_following_relationships()
        return
    with caplog.at_level('INFO', logger='nnscaler.autodist.spmd_solver'):
        solver.build_following_relationships()
    # The retry reports nothing a second time and leaves the bookkeeping accurate.
    assert not [r for r in caplog.records if 'force_replica_threshold' in r.message]
    assert ops.index(squeeze) not in solver._size_pruned
    assert solver._op_partitions[ops.index(sigmoid)][0] is old[0]
    (chosen,) = solver._op_partitions[ops.index(squeeze)]
    assert chosen.ir_cell.inputs()[0].shape == (4, 1)
    assert chosen.ir_cell.outputs()[0].shape == (4,)
