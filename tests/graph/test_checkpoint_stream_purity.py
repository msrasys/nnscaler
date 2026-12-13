# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from collections import OrderedDict

import pytest
import torch

from nnscaler import ModuleStreamRule
from nnscaler.graph.function.pyfunc import IRPyFunc
from nnscaler.graph.schedule.checkpoint_prefetch import plan_checkpoints
from nnscaler.graph.schedule.module_streams import checkpoint_stream
from nnscaler.ir.cten import IRObject
from nnscaler.ir.tensor import IRFullTensor


def operation(signature, inputs, output):
    node = IRPyFunc(signature, inputs, [output])
    node.module_stack = OrderedDict(block=torch.nn.Module)
    return node


def update(target, key='key', value=1):
    return operation('nnscaler.runtime.function.setitem', [target, key, value],
                     IRObject('updated', value={}))


RULE = ModuleStreamRule('block', stream='recompute', recompute_only=True)


@pytest.mark.parametrize('prefetch_first', [False, True])
def test_prefetch_and_ordinary_replay_must_share_a_stream(prefetch_first):
    prefetch = ModuleStreamRule('block', stream='default', recompute_only=True,
                                recompute_prefetch_on='dispatch')
    node = operation('torch.cos', [], IRObject('out', value=None))
    node.recompute = 0
    with pytest.raises(ValueError, match='Conflicting recompute streams'):
        plan_checkpoints([node], [prefetch, RULE] if prefetch_first else [RULE, prefetch])


def test_fresh_checkpoint_kwargs_can_be_updated_repeatedly():
    first = update({'causal': True}, 'max_length', IRObject('length', value=8192))
    second = update(first.output(0), 'deterministic', True)
    assert checkpoint_stream([first, second], [RULE]) == 'recompute'


@pytest.mark.parametrize('constant', [False, True])
def test_external_dictionary_mutation_is_rejected_even_when_constant(constant):
    node = update(IRObject('caller_state', value={}, is_constant=constant))
    with pytest.raises(ValueError, match='pure operations.*setitem'):
        checkpoint_stream([node], [RULE])


def test_nested_external_dictionary_alias_is_not_owned():
    external = IRObject('caller_state', value={})
    fresh = update({'nested': external})
    alias = operation('nnscaler.runtime.function.getitem', [fresh.output(0), 'nested'],
                      IRObject('nested', value={}))
    mutation = update(alias.output(0))
    with pytest.raises(ValueError, match='pure operations.*setitem'):
        checkpoint_stream([fresh, alias, mutation], [RULE])


def test_dictionary_created_outside_checkpoint_is_not_owned():
    first = update({})
    second = update(first.output(0))
    with pytest.raises(ValueError, match='pure operations.*setitem'):
        checkpoint_stream([second], [RULE])


def test_tensor_setitem_is_still_rejected():
    node = update(IRFullTensor((4,), dtype=torch.float32), 0)
    with pytest.raises(ValueError, match='pure operations.*setitem'):
        checkpoint_stream([node], [RULE])


@pytest.mark.parametrize('dropout,allowed', [(0.0, True), (0.25, False),
                         (IRObject('dropout_p', value=0.0, is_constant=False), False)])
def test_attention_replay_requires_deterministic_dropout(dropout, allowed):
    node = operation('torch.nn.functional.scaled_dot_product_attention', [], IRObject('out', value=None))
    node.kwargs['dropout_p'] = dropout
    if allowed:
        assert checkpoint_stream([node], [RULE]) == 'recompute'
    else:
        with pytest.raises(ValueError, match='pure operations.*scaled_dot_product_attention'):
            checkpoint_stream([node], [RULE])


@pytest.mark.parametrize('name', ['dropout1d', 'dropout2d', 'dropout3d', 'alpha_dropout',
                                  'feature_alpha_dropout', 'rrelu', 'gumbel_softmax'])
def test_random_functions_cannot_be_reordered(name):
    node = operation(f'torch.nn.functional.{name}', [], IRObject('out'))
    with pytest.raises(ValueError, match='pure operations'):
        checkpoint_stream([node], [RULE])


def test_positional_attention_dropout_and_output_writes():
    out = IRObject('out')
    writes = operation('torch.add', [], out)
    writes.kwargs['out'] = out
    for node in (operation('torch.nn.functional.scaled_dot_product_attention', [out] * 4 + [0.2], out),
                 operation('_operator.iadd', [out, 1], out), writes):
        with pytest.raises(ValueError, match='pure operations'):
            checkpoint_stream([node], [RULE])
