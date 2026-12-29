# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""State reconstruction must agree for merged files and direct policy changes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nnscaler.runtime.checkpoint import _ModuleStateReader
from nnscaler.runtime.module import AttrMeta, ParallelModule


def _meta(start=0, stop=4, size=4):
    return AttrMeta(0, True, 'p', (size,), (slice(start, stop),), 1, torch.float32, (stop - start,))


def _state(values, step=2):
    return {'state': {0: {'step': torch.tensor(float(step)), 'exp_avg': torch.tensor(values)}},
            'param_groups': [{'params': [0]}]}


def _read(method, maps, states, zero):
    if method == 'merge':
        return ParallelModule.merge_opt_state_dicts(maps, states, zero)['state'][0]
    extras = [
        SimpleNamespace(param_area_map=m, origin_shared_param_names=[],
                        model_idx2opt_idx=z[0], opt_idx2ranks=z[1], zero=z[2],
                        zero3_param_metadata=z[3],
                        # The reader checks the number of ranks against the dedup group sizes.
                        compute_config=SimpleNamespace(module_dedup_group_size=1, optimizer_dedup_group_size=1))
        for m, z in zip(maps, zero)
    ]
    reader = _ModuleStateReader(extras, [], states)
    state = reader.read_optimizer('p')
    return {k: v if k == 'step' else v.slice_tensor((slice(0, v.shape[0]),)) for k, v in state.items()}


@pytest.mark.parametrize('method', ['merge', 'reshard'])
@pytest.mark.parametrize('damage', [None, 'step', 'keys', 'dtype', 'shape', 'omitted', 'empty'])
def test_zero_bucket_validates_all_ranks(method, damage):
    maps = [{'p': _meta()}] * 2
    zero = [({0: (0, 0, 4, (4,))}, {0: ([0, 1], 4)}, 1, None)] * 2
    states = [_state([1., 2.]), _state([3., 4.])]
    second = states[1]['state'][0]
    if damage == 'step':
        second['step'] -= 1
    elif damage == 'keys':
        second['exp_avg_sq'] = torch.ones(2)
    elif damage == 'dtype':
        second['exp_avg'] = second['exp_avg'].double()
    elif damage == 'shape':
        second['exp_avg'] = second['exp_avg'][:1]
    elif damage == 'omitted':
        states.pop()
    elif damage == 'empty':
        second.clear()

    if damage:
        with pytest.raises(ValueError, match='optimizer state'):
            _read(method, maps, states, zero)
    else:
        saved = _read(method, maps, states, zero)
        assert torch.equal(saved['exp_avg'], torch.arange(1., 5.))
        saved['step'] += 1
        assert states[0]['state'][0]['step'].item() == 2


@pytest.mark.parametrize('method', ['merge', 'reshard'])
def test_missing_tp_piece_is_not_a_replica(method):
    zero = [({0: 0}, {0: None}, 1, None)] * 2
    with pytest.raises(ValueError, match='Incomplete'):
        _read(method, [{'p': _meta(0, 2)}, {'p': _meta(2, 4)}], [_state([1., 2.])], zero)
    # The first replica may have no state, in which case a later copy is authoritative.
    values = torch.arange(4.)
    result = _read(method, [{'p': _meta()}] * 2, [{'state': {}}, _state(values.tolist())], zero)
    assert torch.equal(result['exp_avg'], values)


@pytest.mark.parametrize('method', ['merge', 'reshard'])
@pytest.mark.parametrize('size', [1, 3])
@pytest.mark.parametrize('aggregate', [False, True])
def test_zero3_does_not_merge_padding_as_a_replica(method, size, aggregate):
    # Keep the non-padding chunk on the second rank to exercise metadata ordering.
    width = (size + 1) // 2
    maps, states, zero, models = [], [], [], []
    for rank, start in enumerate((width, 0)):
        name = f'p_{rank}'
        end = min(start + width, size)
        info = dict(orig_name='p', attr_name=name, start=start, end=end, chunk_size=width)
        maps.append({name: _meta(0, size, size)})
        values = list(range(start, end)) + [-99] * (width - (end - start))
        models.append({name: torch.tensor(values, dtype=torch.float32)})
        states.append(_state([float(x) for x in values]))
        zero.append(({0: (0, 0, width, (width,))}, {0: ([0, 1], width * 2 if aggregate else width)}, 3, {name: info}))
    expected = torch.arange(size, dtype=torch.float32)
    assert torch.equal(_read(method, maps, states, zero)['exp_avg'], expected)
    merged = ParallelModule.merge_model_state_dicts(models, maps, zero)
    assert torch.equal(merged['p'], expected)


@pytest.mark.parametrize('rank', range(4))
def test_zero3_padding_only_rank_has_fixed_width(rank):
    from nnscaler.runtime.adapter.reducer import Reducer
    from tests.utils import mock_reducer_env

    with mock_reducer_env(rank, 4):
        reducer = Reducer([0, 1, 2, 3], zero=3)
        weight = torch.nn.Parameter(torch.ones(1))
        reducer.add_param(weight)
        reducer.build_buckets()
        info = reducer.get_z3_info(weight)
        assert (info.start, info.end) == (min(rank, 1), 1)
        assert info.numel_with_padding() == weight.numel() == 1
        assert weight.item() == float(rank == 0)


@pytest.mark.parametrize('method', ['merge', 'reshard'])
def test_zero3_aggregate_size_must_still_cover_parameter(method):
    # The file is half the declared width, but the last parameter requires
    # the second half. This is a truncated file, not aggregate metadata.
    maps = [{'p': _meta()}] * 2
    zero = [({0: (0, 2, 4, (2,))}, {0: ([0, 1], 4)}, 3, None)] * 2
    with pytest.raises(ValueError, match='Invalid ZeRO-3 optimizer state range'):
        _read(method, maps, [_state([1., 2.]), _state([3., 4.])], zero)


def test_merge_zero_scratch_preserves_workspace_allocation(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    maps = [{'p': _meta()}] * 2
    zero = [({0: (0, 0, 4, (4,))}, {0: ([0, 1], 4)}, 1, None)] * 2
    states = [_state([1., 2.]), _state([3., 4.])]
    expected = torch.arange(1., 5.)
    zeros = Mock(wraps=torch.zeros)
    monkeypatch.setattr(torch, 'zeros', zeros)
    normal = _read('merge', maps, states, zero)
    zeros.assert_not_called()
    assert torch.equal(normal['exp_avg'], expected)

    class Workspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    with Workspace():
        workspace = _read('merge', maps, states, zero)
    zeros.assert_called_once_with((4,), dtype=torch.float32, device='cpu')
    assert torch.equal(workspace['exp_avg'], expected)
