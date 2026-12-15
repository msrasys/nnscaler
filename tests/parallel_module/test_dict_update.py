"""Dynamic dictionary updates must survive FX DCE and IR constant folding."""

import pytest
import torch

from nnscaler import ComputeConfig, parallelize
from nnscaler.parallel import _load_parallel_module_class
from ..utils import replace_all_device_with, new_empty


class UpdatedKwargs(torch.nn.Module):
    def forward(self, sample):
        kwargs = dict(scale=2, bias=0)
        before = sample['x'] * kwargs['scale']
        result = kwargs.update(sample['settings'], bias=sample['bias'])
        assert result is None
        return before + sample['x'] * kwargs['scale'] + kwargs['bias']


class KeywordUpdate(torch.nn.Module):
    def forward(self, sample):
        kwargs = dict(causal=True)
        kwargs.update(max_seqlen_q=sample['limit'])
        return sample['x'] + kwargs['max_seqlen_q']


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('model_type', [UpdatedKwargs, KeywordUpdate])
def test_generated_dict_updates_follow_runtime_values(tmp_path, model_type):
    model = model_type()
    def sample(scale, bias, limit):
        return dict(x=torch.ones(2, 4), settings=dict(scale=scale, bias=99), bias=bias, limit=limit)
    parallelize(model, {'sample': sample(3, 5, 8)}, 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    cls = _load_parallel_module_class(model_type, gen_savedir=tmp_path, rank=0)
    generated = new_empty(cls, device='cpu', init_params=True)
    for data in [sample(7, 11, 16), sample(13, 17, 32)]:
        torch.testing.assert_close(generated(data), model(data))


class TensorUpdate(torch.nn.Module):
    def forward(self, x, scale, bias):
        data = dict(scale=x, bias=bias)
        alias = data
        before = x * data['scale']
        alias.update([('scale', scale), ('bias', scale)], bias=bias)
        return before + x * data['scale'] + data['bias']


class DynamicLookup(torch.nn.Module):
    def forward(self, x, options, key):
        return x * options['scales'][key]


@replace_all_device_with('cpu', force=True)
def test_updates_change_tensor_gradients_and_preserve_aliases(tmp_path):
    model = TensorUpdate()
    def inputs(a, b, c):
        return {k: torch.full((2, 4), v, requires_grad=True) for k, v in zip(('x', 'scale', 'bias'), (a,b,c))}
    parallelize(model, inputs(2., 3., 5.), 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(TensorUpdate, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    args = inputs(2., 7., 11.)
    reference = inputs(2., 7., 11.)
    actual = generated(**args)
    expected = model(**reference)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), tuple(args.values())),
                               torch.autograd.grad(expected.sum(), tuple(reference.values())))


@replace_all_device_with('cpu', force=True)
def test_nested_container_and_key_both_remain_dynamic(tmp_path):
    model = DynamicLookup()
    example = dict(x=torch.ones(2, 4), options={'scales': {'a': 3., 'b': 5.}}, key='a')
    parallelize(model, example, 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(DynamicLookup, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    values = dict(x=torch.ones(2, 4), options={'scales': {'a': 7., 'b': 11.}}, key='b')
    torch.testing.assert_close(generated(**values), model(**values))


class PositionalUpdate(torch.nn.Module):
    def forward(self, x, source, key):
        table = dict(a=x)
        table.update(source)
        return x * table[key]


@replace_all_device_with('cpu', force=True)
def test_positional_update_reads_all_runtime_keys(tmp_path):
    model = PositionalUpdate()
    parallelize(model, dict(x=torch.ones(2, 4), source={'a': 3.}, key='a'), 'dp',
                ComputeConfig(1, 1, constant_folding=True), gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(PositionalUpdate, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    inputs = dict(x=torch.ones(2, 4), source={'a': 7., 'b': 11.}, key='b')
    torch.testing.assert_close(generated(**inputs), model(**inputs))
