#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import pytest
from contextlib import nullcontext
from pathlib import Path

import nnscaler
from nnscaler.graph.gener.gen import IRAdapterGener
from nnscaler.graph import IRGraph
from nnscaler.graph.segment import IRSegment
from nnscaler.graph.schedule.schedplan import SchedulePlan
from nnscaler.graph.parser.converter import convert_model
from nnscaler.ir.operator import IRFwOperation, IRDataOperation
from nnscaler.ir.tensor import IRFullTensor
from nnscaler.ir.adapter import IRWeightReducer
from nnscaler.flags import CompileFlag
from nnscaler.parallel import ComputeConfig, _load_parallel_module_class, parallelize
from ...utils import new_empty

import torch
import tempfile
import importlib

from ...utils import replace_all_device_with, raises_with_cause


def make_param(shape, dtype) -> IRFullTensor:
    param = IRFullTensor(shape=shape, dtype=dtype, requires_grad=True)
    param.as_param()
    return param


class ReducerModule(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))
        self.param2 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))

    def forward(self, x):
        x = torch.matmul(x, self.param1)
        x = torch.matmul(x, self.param2)
        x = x + self.param1
        x = torch.sum(x)
        return x


def build_graph(model_cls=ReducerModule):
    # build graph
    model = model_cls()
    with tempfile.TemporaryDirectory() as tempdir:
        graph = convert_model(
            model,
            {'x': torch.randn([128, 128], dtype=torch.float32)},
            attr_savedir=tempdir,
            constant_folding=True
        )
    graph.backward(graph.output(0))
    return graph


@replace_all_device_with('cpu')
def test_cross_segment_weight_reducer():

    graph = build_graph()
    [matmul1, matmul2, add, sum] = graph.select(ntype=IRFwOperation)
    graph.group([matmul1, matmul2])
    graph.group([add, sum])

    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            graph.assign(node, idx)

    print(graph.extra_repr())

    # build reducer
    graph = IRAdapterGener.gen_weight(graph)
    print(graph.extra_repr())
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert len(reducers[0].inputs()) == 1
    assert reducers[0].input(0) == matmul1.input(1)
    assert reducers[0].device == (0, 1)
    assert reducers[0].nreplicas == 1


@replace_all_device_with('cpu')
def test_replicate_shared_param():
    # default: reducer_replicated_params=False, no reducers for replicated weights
    assert not CompileFlag.reducer_replicated_params
    graph = build_graph()
    for node in graph.select(ntype=IRFwOperation):
        sn1, sn2 = graph.replicate(node, 2)
        graph.assign(sn1, 0)
        graph.assign(sn2, 1)

    graph = IRAdapterGener.gen_weight(graph)
    print(graph.extra_repr())

    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 0

    old_flag = CompileFlag.reducer_replicated_params
    try:
        # with reducer_replicated_params=True, reducers are generated with nreplicas
        CompileFlag.reducer_replicated_params = True
        graph = IRAdapterGener.gen_weight(graph)
        reducers = graph.select(ntype=IRWeightReducer)
        assert len(reducers) > 0
        for reducer in reducers:
            assert reducer.nreplicas == 2
            assert reducer.device == (0, 1)
    finally:
        CompileFlag.reducer_replicated_params = old_flag


class SimpleModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))
        self.param2 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))

    def forward(self, x):
        x = torch.matmul(x, self.param1)
        x = torch.matmul(x, self.param2)
        x = torch.sum(x)
        return x


@replace_all_device_with('cpu')
def test_tp_partitioned_weight():
    """
    All Params are partitioned.
    """
    def _get_reducers(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModule)
            [matmul1, matmul2, sum] = graph.select(ntype=IRFwOperation)
            for node in graph.select(ntype=IRFwOperation):
                if node == matmul1:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=1, num=2)
                else:
                    nodes = graph.replicate(node, 2)
                sn1, sn2 = nodes
                graph.assign(sn1, 0)
                graph.assign(sn2, 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [matmul1, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag

    reducers, [matmul1, matmul2, sum] = _get_reducers(reducer_replicated_params=False)
    assert len(reducers) == 0

    reducers, [matmul1, matmul2, sum] = _get_reducers(reducer_replicated_params=True)
    assert len(reducers) == 1
    assert reducers[0].nreplicas == 2
    assert reducers[0].device == (0, 1)
    # param2 is replicated. reducer is generated when reducer_replicated_params is True
    assert reducers[0].input(0).parent == matmul2.input(1).parent


class SimpleModule2ConsumersTp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))
        self.param2 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))

    def forward(self, x):
        x = torch.matmul(x, self.param1)
        x = x + self.param1
        x = torch.matmul(x, self.param2)
        x = torch.sum(x)
        return x


@replace_all_device_with('cpu')
def test_tp_partitioned_weight_2_consumers():
    # partition param1
    def _get_reducers1(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModule2ConsumersTp)
            [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
            for node in graph.select(ntype=IRFwOperation):
                if node == matmul1:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
                elif node == add:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
                else:
                    nodes = graph.replicate(node, 2)
                sn1, sn2 = nodes
                graph.assign(sn1, 0)
                graph.assign(sn2, 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [matmul1, add, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag

    reducers, [matmul1, add, matmul2, sum] = _get_reducers1(reducer_replicated_params=False)
    assert len(reducers) == 0
    reducers, [matmul1, add, matmul2, sum] = _get_reducers1(reducer_replicated_params=True)
    assert len(reducers) == 1
    assert reducers[0].nreplicas == 2
    assert reducers[0].device == (0, 1)
    # param2 is replicated. reducer is generated when reducer_replicated_params is True
    assert reducers[0].input(0).parent == matmul2.input(1).parent

    # partition param2
    def _get_reducers2(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModule2ConsumersTp)
            [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
            for node in graph.select(ntype=IRFwOperation):
                if node == matmul2:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
                else:
                    nodes = graph.replicate(node, 2)
                sn1, sn2 = nodes
                graph.assign(sn1, 0)
                graph.assign(sn2, 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [matmul1, add, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag
    reducers, [matmul1, add, matmul2, sum] = _get_reducers2(reducer_replicated_params=False)
    assert len(reducers) == 0
    reducers, [matmul1, add, matmul2, sum] = _get_reducers2(reducer_replicated_params=True)
    assert len(reducers) == 1
    assert reducers[0].nreplicas == 2
    assert reducers[0].device == (0, 1)
    # param2 is replicated. reducer is generated when reducer_replicated_params is True
    assert reducers[0].input(0).parent == matmul1.input(1).parent


@replace_all_device_with('cpu')
def test_tp_partitioned_weight_2_consumers_mismatched_devices():
    # Both consumers partition param1 the same way, but their partitions are assigned to
    # devices in opposite orders, so each device holds two different sub-tensors of param1.
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    for node in graph.select(ntype=IRFwOperation):
        if node in (matmul1, add):
            nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
        else:
            nodes = graph.replicate(node, 2)
        if node == add:
            nodes = nodes[::-1]
        for device, sn in enumerate(nodes):
            graph.assign(sn, device)

    with pytest.raises(RuntimeError, match='multiple different sub-tensors on device'):
        IRAdapterGener.gen_weight(graph)


@replace_all_device_with('cpu')
def test_replicated_2_consumers_1gpu():
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    # partition param1
    for node in graph.select(ntype=IRFwOperation):
        if node == matmul1:
            nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=1)
        elif node == add:
            nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=1)
        else:
            nodes = graph.replicate(node, 1)
        sn1, = nodes
        graph.assign(sn1, 0)

    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 0

    # partition param2
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    for node in graph.select(ntype=IRFwOperation):
        if node == matmul2:
            nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=1)
        else:
            nodes = graph.replicate(node, 1)
        sn1, = nodes
        graph.assign(sn1, 0)

    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 0


class SimpleModule2ConsumersSP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128], dtype=torch.float32))
        self.param2 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))

    def forward(self, x):
        x = x * self.param1
        x = x + self.param1
        x = torch.matmul(x, self.param2)
        x = torch.sum(x)
        return x


@replace_all_device_with('cpu')
def test_tp_partitioned_input_2_consumers_allreduce():
    # partition input
    graph = build_graph(model_cls=SimpleModule2ConsumersSP)
    [mul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    for node in graph.select(ntype=IRFwOperation):
        if node == mul1 or node == matmul2:
            nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
        elif node == add:
            nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
        else:
            nodes = graph.replicate(node, 2)
        sn1, sn2 = nodes
        graph.assign(sn1, 0)
        graph.assign(sn2, 1)

    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert reducers[0].device == (0, 1)
    assert reducers[0].nreplicas == 1
    assert set([reducers[0].input(0).parent, reducers[0].input(1).parent]) ==\
        set([mul1.input(1).parent, matmul2.input(1).parent])


@nnscaler.register_op('a b, b c : / -> a c')
def no_grad_matmul(x, w):
    """Custom op that asks nnscaler to skip grad all-reduce on input 0."""
    return x @ w


@nnscaler.register_op('a b, b : / -> a b')
def no_grad_add(x, w):
    """Custom op that asks nnscaler to skip grad all-reduce on input 0."""
    return x + w


@nnscaler.register_op('a b, b : / -> a b')
def no_grad_mul(x, w):
    """Custom op that asks nnscaler to skip grad all-reduce on input 0."""
    return x * w


class SimpleModuleNoReduce(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128], dtype=torch.float32))
        self.param2 = torch.nn.Parameter(torch.zeros([128, 128], dtype=torch.float32))

    def forward(self, x):
        x = no_grad_mul(x, self.param1)
        x = no_grad_add(x, self.param1)
        x = no_grad_matmul(x, self.param2)
        x = torch.sum(x)
        return x


@replace_all_device_with('cpu')
def test_tp_partitioned_input_2_consumers_noreduce():
    def _get_reducers(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModuleNoReduce)
            [mul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
            for node in graph.select(ntype=IRFwOperation):
                if node == mul1 or node == matmul2:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
                elif node == add:
                    nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
                else:
                    nodes = graph.replicate(node, 2)
                sn1, sn2 = nodes
                graph.assign(sn1, 0)
                graph.assign(sn2, 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [mul1, add, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag

    # partition input
    reducers, _ = _get_reducers(reducer_replicated_params=False)
    assert len(reducers) == 0

    reducers, [mul1, add, matmul2, sum] = _get_reducers(reducer_replicated_params=True)

    assert len(reducers) == 1
    assert reducers[0].device == (0, 1)
    assert reducers[0].nreplicas == 2
    assert set([reducers[0].input(0).parent, reducers[0].input(1).parent]) ==\
        set([mul1.input(1).parent, matmul2.input(1).parent])


@replace_all_device_with('cpu')
def test_pp_no_shared_tp():
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    graph.group([matmul1, add])
    graph.group([matmul2, sum])

    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            if node == matmul1:
                nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
            elif node == add:
                nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
            else:
                nodes = graph.replicate(node, 2)
            sn1, sn2 = nodes
            sn1, sn2 = nodes
            graph.assign(sn1, idx * 2)
            graph.assign(sn2, idx * 2 + 1)

    # build reducer
    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 0


@replace_all_device_with('cpu')
def test_pp_shared_tp():
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    graph.group([matmul1])
    graph.group([add, matmul2, sum])

    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            if node == matmul1:
                nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
            elif node == add:
                nodes = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
            else:
                nodes = graph.replicate(node, 2)
            sn1, sn2 = nodes
            graph.assign(sn1, idx * 2)
            graph.assign(sn2, idx * 2 + 1)

    # build reducer
    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 2
    assert reducers[0].nreplicas == 1
    assert reducers[1].nreplicas == 1
    assert set([reducers[0].device, reducers[1].device]) == {(0, 2), (1, 3)}
    assert reducers[0].input(0).parent == reducers[1].input(0).parent


@replace_all_device_with('cpu')
def test_pp_shared_replicated():
    graph = build_graph(model_cls=SimpleModule2ConsumersTp)
    [matmul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    graph.group([matmul1])
    graph.group([add, matmul2, sum])

    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            nodes = graph.replicate(node, 2)
            sn1, sn2 = nodes
            graph.assign(sn1, idx * 2)
            graph.assign(sn2, idx * 2 + 1)

    # build reducer
    with pytest.raises(RuntimeError):
        # we should be able to support this case.
        # but currently the pre-check in gen_weights will raise error.
        graph = IRAdapterGener.gen_weight(graph)
        # reducers = graph.select(ntype=IRWeightReducer)
        # assert len(reducers) == 2
        # assert reducers[0].nreplicas == 1
        # assert reducers[1].nreplicas == 1
        # assert reducers[0].device == (0, 2)
        # assert reducers[1].device == (1, 3)
        # assert reducers[0].input(0).parent == reducers[1].input(0).parent


@replace_all_device_with('cpu')
def test_pp_shared_no_reduce():
    def _get_reducers(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModuleNoReduce)
            [mul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
            graph.group([mul1])
            graph.group([add, matmul2, sum])

            for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
                if not segment.isfw():
                    continue
                for node in segment.nodes():
                    if node == mul1 or node == matmul2 or node == add:
                        nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
                    else:
                        nodes = graph.replicate(node, 2)
                    sn1, sn2 = nodes
                    graph.assign(sn1, idx * 2)
                    graph.assign(sn2, idx * 2 + 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [mul1, add, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag

    # PP + all replicated + no-grad-reduce
    # will always use reducer_replicated_params internally.
    reducers = _get_reducers(reducer_replicated_params=False)[0]
    assert len(reducers) == 1
    assert reducers[0].nreplicas == 2
    assert reducers[0].device == (0, 1, 2, 3)

    reducers = _get_reducers(reducer_replicated_params=True)[0]
    assert len(reducers) == 2
    assert reducers[0].nreplicas == 2
    assert reducers[1].nreplicas == 2
    assert reducers[0].device == (0, 1, 2, 3)
    assert reducers[1].device == (2, 3)
    assert reducers[0].input(0).parent != reducers[1].input(0).parent


@replace_all_device_with('cpu')
def test_pp_no_shared_allreduce():
    graph = build_graph(model_cls=SimpleModule2ConsumersSP)
    [mul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
    graph.group([mul1, add])
    graph.group([matmul2, sum])

    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            if node == mul1 or node == matmul2 or node == add:
                nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
            else:
                nodes = graph.replicate(node, 2)
            sn1, sn2 = nodes
            graph.assign(sn1, idx * 2)
            graph.assign(sn2, idx * 2 + 1)

    # build reducer
    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 2
    for reducer in reducers:
        assert reducer.nreplicas == 1
    assert set([reducers[0].device, reducers[1].device]) == set([(0, 1), (2, 3)])
    assert set([reducers[0].input(0).parent, reducers[1].input(0).parent]) ==\
        set([mul1.input(1).parent, matmul2.input(1).parent])


class SimpleModule2ConsumersSP3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param1 = torch.nn.Parameter(torch.zeros([128], dtype=torch.float32))

    def forward(self, x):
        x = x * self.param1
        x = x + self.param1
        x = x / self.param1
        x = torch.sum(x)
        return x


@replace_all_device_with('cpu')
def test_pp_shared_allreduce():
    # partition input
    graph = build_graph(model_cls=SimpleModule2ConsumersSP3)
    [mul1, add, div, sum] = graph.select(ntype=IRFwOperation)
    graph.group([mul1, add])
    graph.group([div, sum])
    for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
        if not segment.isfw():
            continue
        for node in segment.nodes():
            if node == mul1 or node == add:
                nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
            elif node == div:
                nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
            else:
                nodes = graph.replicate(node, 2)
            sn1, sn2 = nodes
            graph.assign(sn1, idx * 2)
            graph.assign(sn2, idx * 2 + 1)

    graph = IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert reducers[0].nreplicas == 1
    assert reducers[0].device == (0, 1, 2, 3)


@replace_all_device_with('cpu')
def test_pp_no_shared_noreduce():
    def _get_reducers(reducer_replicated_params=False):
        old_flag = CompileFlag.reducer_replicated_params
        try:
            CompileFlag.reducer_replicated_params = reducer_replicated_params
            graph = build_graph(model_cls=SimpleModuleNoReduce)
            [mul1, add, matmul2, sum] = graph.select(ntype=IRFwOperation)
            graph.group([mul1, add])
            graph.group([matmul2, sum])

            for idx, segment in enumerate(graph.select(ntype=IRSegment, flatten=False)):
                if not segment.isfw():
                    continue
                for node in segment.nodes():
                    if node == mul1 or node == matmul2 or node == add:
                        nodes = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
                    else:
                        nodes = graph.replicate(node, 2)
                    sn1, sn2 = nodes
                    graph.assign(sn1, idx * 2)
                    graph.assign(sn2, idx * 2 + 1)

            graph = IRAdapterGener.gen_weight(graph)
            reducers = graph.select(ntype=IRWeightReducer)
            return reducers, [mul1, add, matmul2, sum]
        finally:
            CompileFlag.reducer_replicated_params = old_flag

    # partition input
    reducers, _ = _get_reducers(reducer_replicated_params=False)
    assert len(reducers) == 0

    reducers, [mul1, add, matmul2, sum] = _get_reducers(reducer_replicated_params=True)

    assert len(reducers) == 2
    for reducer in reducers:
        assert reducer.nreplicas == 2
    assert set([reducers[0].device, reducers[1].device]) == set([(0, 1), (2, 3)])
    assert set([reducers[0].input(0).parent, reducers[1].input(0).parent]) ==\
        set([mul1.input(1).parent, matmul2.input(1).parent])


@replace_all_device_with('cpu')
def test_reducer_partially_shared_part():
    graph = build_graph()
    [matmul1, matmul2, add, sum] = graph.select(ntype=IRFwOperation)

    m1, m2 = graph.partition(matmul1, matmul1.algorithm('dim'), idx=0, dim=1, num=2)
    graph.assign(m1, 0)
    graph.assign(m2, 1)

    add1, add2 = graph.partition(add, add.algorithm('dim'), idx=0, dim=1, num=2)
    graph.assign(add1, 0)
    graph.assign(add2, 1)

    for node in [matmul2, sum]:
        sn1, sn2 = graph.replicate(node, 2)
        graph.assign(sn1, 0)
        graph.assign(sn2, 1)

    print(graph.extra_repr())

    with pytest.raises(RuntimeError):
        graph = IRAdapterGener.gen_weight(graph)
    print(graph.extra_repr())


def pas_intra_reducer(graph: IRGraph, config: ComputeConfig):
    dataloader = graph.nodes()[0]
    sn0, sn1 = graph.replicate(dataloader, 2)
    graph.assign(sn0, 0)
    graph.assign(sn1, 1)

    fw_nodes = graph.select(ntype=IRFwOperation)

    for i, node in enumerate(fw_nodes):
        if i == 1:
            sn0, sn1 = graph.partition(node, node.algorithm('dim'), idx=1, dim=0, num=2)
        else:
            sn0, sn1 = graph.replicate(node, 2)
        graph.assign(sn0, 0)
        graph.assign(sn1, 1)
    return graph


@replace_all_device_with('cpu')
def test_intra_scale_unit_reducers():
    compute_config = ComputeConfig(
        plan_ngpus=2,
        runtime_ngpus=4,
        constant_folding=True,
        use_zero=True,
        use_end2end=True,
    )
    model = ReducerModule()
    with tempfile.TemporaryDirectory() as tempdir:
        parallelize(
            model,
            {'x': torch.randn([128, 128], dtype=torch.float32)},
            pas_intra_reducer,
            compute_config,
            gen_savedir=tempdir,
            reuse='match',
            load_module=False,
        )
        for i in range(4):
            module_class = _load_parallel_module_class(ReducerModule, gen_savedir=Path(tempdir), rank=i)
            m = new_empty(module_class)
            assert len(m.reducers) == 2
            reducer0, reducer1 = m.reducers
            assert len(reducer0.params) == 1
            assert reducer0.params[0].shape == torch.Size([128, 128])
            assert len(reducer1.params) == 1
            assert reducer1.params[0].shape == torch.Size([64, 128])


@replace_all_device_with('cpu')
@pytest.mark.parametrize('model_cls,split_at', [
    (SimpleModule2ConsumersSP, 1),
    (SimpleModule2ConsumersSP3, 1),
    (SimpleModule2ConsumersSP3, 2),
    (SimpleModuleNoReduce, 1),
])
@pytest.mark.parametrize('partition_input', [None, 0, 1])
@pytest.mark.parametrize('reduce_replicated_params', [False, True])
def test_colocated_segments_weight_reducers(
    monkeypatch, model_cls, split_at, partition_input, reduce_replicated_params
):
    monkeypatch.setattr(CompileFlag, 'reducer_replicated_params', reduce_replicated_params)
    graph = build_graph(model_cls)
    nodes = graph.select(ntype=IRFwOperation)
    shared_weight = nodes[0].input(1).parent
    other_weights = {
        weight for weight in graph.attributes() if weight.is_param() and weight.grad is not None
    } - {shared_weight}
    shared_consumers = graph.consumers(shared_weight)
    graph.group(nodes[:split_at])
    graph.group(nodes[split_at:])

    for node in nodes:
        if node in shared_consumers and partition_input is not None:
            parts = graph.partition(node, node.algorithm('dim'), idx=partition_input, dim=0, num=2)
        else:
            parts = graph.replicate(node, 2)
        for device, part in enumerate(parts):
            graph.assign(part, device)

    IRAdapterGener.gen_weight(graph)
    actual = {}
    for reducer in graph.select(ntype=IRWeightReducer):
        assert reducer.device == (0, 1)
        for param in reducer.inputs():
            assert param.parent not in actual
            actual[param.parent] = reducer.nreplicas

    expected = {weight: 2 for weight in other_weights} if reduce_replicated_params else {}
    if partition_input == 0 and model_cls is not SimpleModuleNoReduce:
        expected[shared_weight] = 1
    elif partition_input != 1 and reduce_replicated_params:
        expected[shared_weight] = 2
    assert actual == expected


class TwoDimTPCPModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(128, bias=False)
        self.proj = torch.nn.Linear(128, 128, bias=False)

    def forward(self, x):
        h = self.norm(x)
        y = self.proj(h)
        return torch.sum(y)


@replace_all_device_with('cpu')
def test_2d_tp_cp_weight_reducers():
    """Verify 2D (TP=2 x CP=2) weight reducers for both TP-replicated norms and TP-sharded linears."""
    graph = build_graph(TwoDimTPCPModule)
    fw_nodes = graph.select(ntype=IRFwOperation)
    norm_node, proj_node, sum_node = fw_nodes

    # Norm: replicated across TP=2 (outer), partitioned along sequence CP=2 (inner) -> 4 sub-ops
    norm_tp = graph.replicate(norm_node, 2)
    for tp_idx, sub_norm in enumerate(norm_tp):
        cp_subs = graph.partition(sub_norm, sub_norm.algorithm('dim'), idx=0, dim=0, num=2)
        for cp_idx, leaf in enumerate(cp_subs):
            graph.assign(leaf, tp_idx * 2 + cp_idx)

    # Linear: partitioned along out_features TP=2 (outer), then sequence CP=2 (inner) -> 4 sub-ops
    proj_tp = graph.partition(proj_node, proj_node.algorithm('dim'), idx=1, dim=0, num=2)
    for tp_idx, sub_proj in enumerate(proj_tp):
        cp_subs = graph.partition(sub_proj, sub_proj.algorithm('dim'), idx=0, dim=0, num=2)
        for cp_idx, leaf in enumerate(cp_subs):
            graph.assign(leaf, tp_idx * 2 + cp_idx)

    sum_subs = graph.replicate(sum_node, 4)
    for dev, leaf in enumerate(sum_subs):
        graph.assign(leaf, dev)

    IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)

    by_devices = {reducer.device: reducer for reducer in reducers}
    # TP-sharded linear shards reduce within each CP subgroup (0, 1) and (2, 3) with nreplicas=1
    assert (0, 1) in by_devices and by_devices[(0, 1)].nreplicas == 1
    assert (2, 3) in by_devices and by_devices[(2, 3)].nreplicas == 1
    # TP-replicated LayerNorm weight has complementary CP grad slices replicated k=2 times across (0, 1, 2, 3)
    assert (0, 1, 2, 3) in by_devices and by_devices[(0, 1, 2, 3)].nreplicas == 2



class ThreeConsumerNoReduce(SimpleModule2ConsumersSP3):
    def forward(self, x):
        x = no_grad_mul(x, self.param1)
        x = no_grad_add(x, self.param1)
        x = no_grad_mul(x, self.param1)
        return x.sum()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('model_cls,nreplicas', [
    (SimpleModule2ConsumersSP3, 1),
    (ThreeConsumerNoReduce, 2),
])
def test_shared_weight_grad_scopes_across_device_groups(model_cls, nreplicas):
    graph = build_graph(model_cls)
    nodes = graph.select(ntype=IRFwOperation)
    for node in nodes:
        graph.group([node])
    for stage, node in enumerate(nodes):
        parts = graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=2)
        for device, part in enumerate(parts):
            graph.assign(part, (stage % 2) * 2 + device)

    IRAdapterGener.gen_weight(graph)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert reducers[0].device == (0, 1, 2, 3)
    assert reducers[0].nreplicas == nreplicas


class MixedGradModeModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(128))

    def forward(self, x):
        x = no_grad_mul(x, self.weight)
        return (x + self.weight).sum()


@replace_all_device_with('cpu')
@pytest.mark.parametrize('first_tp_size', [1, 2])
def test_pp_shared_grad_coverage(tmp_path, first_tp_size):
    graphs = []

    def policy(graph, cfg):
        nodes = graph.select(ntype=IRFwOperation)
        graph.staging([nodes[0], nodes[1]])
        stages = [stage for stage in graph.select(ntype=IRSegment, flatten=False) if stage.isfw()]
        offset = 0
        for stage, size in zip(stages, (first_tp_size, 2)):
            for node in stage.nodes():
                if size == 1:
                    graph.assign(node, offset)
                else:
                    parts = graph.replicate(node, size) if node.name == 'identity' else \
                        graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=size)
                    for device, part in enumerate(parts):
                        graph.assign(part, offset + device)
            offset += size
        for node in graph.select(ntype=IRDataOperation):
            for device, part in enumerate(graph.replicate(node, cfg.plan_ngpus)):
                graph.assign(part, device)
        cfg.apply_pipeline_scheduler(graph, len(stages), 4, '1f1b')
        graphs.append(graph)
        return graph

    # A duplicated full contribution cannot be summed with partial contributions.
    expected = (
        raises_with_cause(RuntimeError, match='Incomplete reduced gradients')
        if first_tp_size == 2 else nullcontext()
    )
    ngpus = first_tp_size + 2
    with expected:
        parallelize(
            MixedGradModeModule(), {'x': torch.ones(128, 128)}, policy,
            ComputeConfig(ngpus, ngpus, use_end2end=True), gen_savedir=tmp_path,
            load_module=False, reuse='override',
        )
    if first_tp_size == 1:
        reducers = graphs[0].select(ntype=IRWeightReducer)
        assert len(reducers) == 1
        assert reducers[0].device == (0, 1, 2)
        assert reducers[0].nreplicas == 1


class OverlappingStageModule(torch.nn.Module):
    """``weight`` feeds three single-op stages; ``private`` replaces it in the last one."""

    def __init__(self, private_last=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(128))
        self.private = torch.nn.Parameter(torch.ones(128)) if private_last else None

    def forward(self, x):
        x = no_grad_mul(x, self.weight)  # s0
        x = no_grad_mul(x, self.weight)  # s1
        w = self.weight if self.private is None else self.private
        return no_grad_mul(x, w).sum()   # s2


def _overlapping_stage_policy(stage_devices, graphs):
    """One stage per op; stage i runs on stage_devices[i], which may overlap."""
    def policy(graph, cfg):
        nodes = graph.select(ntype=IRFwOperation)
        graph.staging(nodes[:3])
        stages = [s for s in graph.select(ntype=IRSegment, flatten=False) if s.isfw()]
        for stage, ranks in zip(stages, stage_devices):
            for node in stage.nodes():
                if len(ranks) == 1:
                    graph.assign(node, ranks[0])
                    continue
                parts = graph.replicate(node, len(ranks)) if node.name == 'identity' else \
                    graph.partition(node, node.algorithm('dim'), idx=0, dim=0, num=len(ranks))
                for rank, part in zip(ranks, parts):
                    graph.assign(part, rank)
        for node in graph.select(ntype=IRDataOperation):
            for rank, part in enumerate(graph.replicate(node, cfg.plan_ngpus)):
                graph.assign(part, rank)
        # Overlapping stages must not run concurrently on one device.
        schedule = SchedulePlan(graph, 1)
        for step, seg in enumerate(stages + [s.mirror for s in reversed(stages)]):
            schedule.add_segment(seg, 0, step)
        schedule.finish()
        graph.bind_schedule(schedule)
        graphs.append(graph)
        return graph
    return policy


def _compile_overlapping_stages(tmp_path, stage_devices, private_last=False):
    """Compile OverlappingStageModule with the given stage placement and return its graph."""
    graphs = []
    ngpus = max(rank for ranks in stage_devices for rank in ranks) + 1
    parallelize(
        OverlappingStageModule(private_last), {'x': torch.ones(128, 128)},
        _overlapping_stage_policy(stage_devices, graphs),
        ComputeConfig(ngpus, ngpus, use_end2end=True),
        gen_savedir=tmp_path, load_module=False, reuse='override',
    )
    return graphs[0]


# Custom policies may place stages on overlapping or unequal device sets.
# gen_weight derives the replica count of a shared no-grad-reduce weight from how
# many devices replicate each segment's contribution and rejects unequal counts.
@replace_all_device_with('cpu')
def test_overlapping_stages_partial_overlap_replicas(tmp_path):
    # s0/s1 on (0, 1), s2 on (1, 2): rank 0 = g0+g1, rank 1 = g0+g1+g2, rank 2 = g2.
    # Every contribution appears exactly twice, so the SUM over (0, 1, 2) is
    # divided by 2 even though the inferred device groups are all singletons.
    graph = _compile_overlapping_stages(tmp_path, ((0, 1), (0, 1), (1, 2)))
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert reducers[0].device == (0, 1, 2)
    assert reducers[0].nreplicas == 2


@replace_all_device_with('cpu')
def test_overlapping_stages_unequal_multiplicity_rejected(tmp_path):
    # s0/s1 on (0, 1), s2 on (0,): rank 0 = g0+g1+g2, rank 1 = g0+g1. g0/g1 appear
    # twice but g2 once, so no single replica divisor is correct and the placement
    # is rejected.
    with raises_with_cause(RuntimeError, match='replicated an unequal number of times'):
        _compile_overlapping_stages(tmp_path, ((0, 1), (0, 1), (0,)))


@replace_all_device_with('cpu')
def test_overlapping_stages_private_param_keeps_shared_group(tmp_path):
    # s0/s1 use `weight` on (0, 1); s2 uses the unrelated `private` on (0,).
    # `weight` has g0+g1 on both ranks and is averaged with nreplicas=2 even
    # though the private consumer splits (0, 1) into singleton device groups.
    graph = _compile_overlapping_stages(tmp_path, ((0, 1), (0, 1), (0,)), private_last=True)
    reducers = graph.select(ntype=IRWeightReducer)
    assert len(reducers) == 1
    assert reducers[0].device == (0, 1)
    assert reducers[0].nreplicas == 2
