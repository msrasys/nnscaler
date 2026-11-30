#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import time
import tempfile

import pytest
import torch

from nnscaler.parallel import _gen_graph
from nnscaler.ir.tensor import IRTensor
from nnscaler.ir.operator import IRFwOperation
from nnscaler.profiler.database import get_func, profile, ProfileDataBase


class NaiveFFN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = torch.nn.Linear(1024, 4096, bias=False)
        self.linear2 = torch.nn.Linear(4096, 1024, bias=False)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x


@pytest.mark.skipif(not torch.cuda.is_available(), reason='lack of gpu devices')
def test_op_profile_times():
    with tempfile.TemporaryDirectory() as tempdir:
        graph, _ = _gen_graph(NaiveFFN(), {'x': torch.randn(2, 128, 1024)}, tempdir, False)
        fc1, relu, fc2 = graph.select(ntype=IRFwOperation)
        fn, shapes, dtypes, requires_grads, values, kwargs = get_func(fc1)
        tic = time.perf_counter()
        profile(fc1, fn, shapes, dtypes, requires_grads, values, **kwargs)
        toc = time.perf_counter()
        # this is always true because the op is very small.
        assert toc - tic < 20, f'op profile time is too long {toc - tic}'


def test_serialize():
    op = IRFwOperation('test', 'cube_test', [IRTensor(shape=[10, 20], dtype=torch.float)], 1)
    db = ProfileDataBase()
    op.set_output(0, IRTensor(shape=[10, 20], dtype=torch.float))
    key1 = db._serialize(op)
    op.set_output(0, IRTensor(shape=[10, 10], dtype=torch.float))
    key2 = db._serialize(op)
    # test different output have different serialize
    assert key1 != key2


def test_cache_key_includes_arguments_and_is_order_independent():
    db = ProfileDataBase()

    def key(dim, **kwargs):
        tensor = IRTensor(shape=[10, 20], dtype=torch.float)
        op = IRFwOperation('test', 'cube_test', [tensor], 1, dim=dim, **kwargs)
        op.set_output(0, tensor)
        return db._serialize(op)

    assert key(0) != key(1)
    assert key(0, scale=1, mode='x') == key(0, mode='x', scale=1)
    assert key(0, options={1: 'x', 'mode': 2}) == key(0, options={'mode': 2, 1: 'x'})
    assert key(0, options={1: 'x'}) != key(0, options={1: 'y'})
    assert db._deserialize(key(0)) == db._deserialize(key(1))


def test_cache_key_keeps_old_format_and_is_stable():
    db = ProfileDataBase()
    tensor = IRTensor(shape=[10, 20], dtype=torch.float)

    plain = IRFwOperation('test', 'cube_test', [tensor], 1)
    plain.set_output(0, tensor)
    # operators without non-tensor arguments keep the old key (shapes : dtypes : requires_grads),
    # so existing profile databases stay valid
    assert db._serialize(plain) == '(10, 20)-(10, 20) : torch.float32-torch.float32 : False-False'

    def make(fn):
        op = IRFwOperation('test', 'cube_test', [tensor], 1, fn=fn)
        op.set_output(0, tensor)
        return db._serialize(op)

    # a function argument is keyed by its name, not by its address
    assert make(torch.relu) == make(torch.relu)
    assert make(torch.relu) != make(torch.tanh)
    assert '0x' not in make(torch.relu)
