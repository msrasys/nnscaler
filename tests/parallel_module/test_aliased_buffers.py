# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import pytest
import torch

from nnscaler.runtime.module import CubeModule


def shard():
    model = CubeModule()
    model.weight = torch.nn.Parameter(torch.arange(8).reshape(2, 4).float())
    model.register_buffer('replica', torch.zeros(2, 4), persistent=False)
    model.add_full_map('weight', 0, True, 'weight', (4, 4), (slice(2, 4), slice(0, 4)), 1)
    model.add_full_map('replica', 1, False, 'reference.weight', (4, 4), (slice(2, 4), slice(0, 4)), 1)
    return model


def test_snapshot_and_full_checkpoint_slicing():
    model = shard()
    aliases = {'reference.weight': 'weight'}
    model.init_aliased_buffers(aliases)
    torch.testing.assert_close(model.replica, model.weight)
    with torch.no_grad():
        model.weight.add_(100)
    assert not torch.equal(model.replica, model.weight)
    state = {'weight': torch.arange(16).reshape(4, 4).float()}
    model.init_aliased_buffers(aliases, state)
    torch.testing.assert_close(model.replica, state['weight'][2:])
    assert 'replica' not in model.state_dict()
    assert not model.replica.requires_grad


@pytest.mark.parametrize('state,exception', [({}, RuntimeError), ({'weight': torch.ones(8, 4)}, ValueError)])
def test_replica_rejects_missing_or_incompatible_weights(state, exception):
    model = shard()
    with pytest.raises(exception):
        model.init_aliased_buffers({'reference.weight': 'weight'}, state)
    assert not model.replica.any()
