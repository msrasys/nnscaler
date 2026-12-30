#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import subprocess
import sys
from functools import partial
from types import SimpleNamespace

import dill
import pytest
import torch

from nnscaler import register_op
from nnscaler.codegen.serialization import CodegenPickler
from nnscaler.ir.cten import IR
from nnscaler.graph.parser.register import CustomizedOps


@register_op('a b -> a b')
def _neg(x):
    return -x


def _registered_during_setup(x):
    return -x


@register_op('a b -> a b')
class _AutogradNeg(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return -x

    @staticmethod
    def backward(ctx, grad):
        return -grad


class _FactoryGraph:
    def __init__(self, nodes):
        self._nodes = nodes

    def nodes(self, *, flatten):
        assert flatten
        return self._nodes


@pytest.mark.parametrize('inherited_apply', [False, True])
def test_cached_registered_factories_load_in_fresh_process(tmp_path, monkeypatch, inherited_apply):
    signatures = [f'{__name__}._neg', f'{__name__}._AutogradNeg.apply']
    if inherited_apply:
        # After tracing, apply can be the inherited C++ class method.
        # Exercise that binding without patching torch.autograd.Function globally.
        apply = super(torch.autograd.Function, _AutogradNeg).apply
        assert apply.__self__ is _AutogradNeg
        monkeypatch.setitem(CustomizedOps.kOpRuntime, signatures[1], apply)
    originals = [CustomizedOps.kOpMap[s] for s in signatures]
    restored = [dill.loads(dill.dumps(f)) for f in originals]
    assert all(a is not b for a, b in zip(originals, restored))
    graph = _FactoryGraph([
        SimpleNamespace(signature=s, _create_fn=(f,))
        for s, f in zip(signatures, restored)
    ])
    payload = {
        'factories': restored,
        'signatures': signatures,
        'module_codegen': SimpleNamespace(execplan=SimpleNamespace(graph=graph)),
    }
    path = tmp_path / 'payload.pkl'
    with path.open('wb') as stream:
        IR.dump(payload, stream, pickler_type=partial(CodegenPickler, module_codegen=payload['module_codegen']))
    # No pre-import of this test module: the factory resolver must import it,
    # including the module of an autograd subclass whose apply is inherited.
    subprocess.run([sys.executable, '-c', '''
import sys
from nnscaler.ir.cten import IR
from nnscaler.graph.parser.register import CustomizedOps
from nnscaler.ir.tensor import IRFullTensor
with open(sys.argv[1], 'rb') as stream:
    payload = IR.load(stream)
for factory, signature in zip(payload['factories'], payload['signatures']):
    assert factory is CustomizedOps.kOpMap[signature]
    node = factory(IRFullTensor((2, 3)).tosub(), signature=signature)
    assert node.signature == signature
for node, factory in zip(payload['module_codegen'].execplan.graph.nodes(flatten=True), payload['factories']):
    assert node._create_fn[0] is factory
''', str(path)], check=True, timeout=60)


def test_factory_registered_only_in_parent_loads_in_worker(tmp_path, monkeypatch):
    signature = f'{__name__}._registered_during_setup'
    assert signature not in CustomizedOps.kOpMap
    # Preserve all registry dictionaries after this dynamically registered op.
    for name, value in vars(CustomizedOps).items():
        if name.startswith('kOp') and isinstance(value, dict):
            monkeypatch.setattr(CustomizedOps, name, dict(value))
    register_op('a b -> a b')(_registered_during_setup)
    path = tmp_path / 'dynamic.pkl'
    with path.open('wb') as stream:
        IR.dump({'factory': CustomizedOps.kOpMap[signature]}, stream,
                pickler_type=partial(CodegenPickler, module_codegen=None))
    subprocess.run([sys.executable, '-c', '''
import sys
from nnscaler.ir.cten import IR
from nnscaler.graph.parser.register import CustomizedOps
from nnscaler.ir.tensor import IRFullTensor
with open(sys.argv[1], 'rb') as stream:
    payload = IR.load(stream)
signature = sys.argv[2]
assert signature not in CustomizedOps.kOpMap
node = payload['factory'](IRFullTensor((2, 3)).tosub(), signature=signature)
assert node.signature == signature
''', str(path), signature], check=True, timeout=60)
