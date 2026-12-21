"""Dynamic dictionary updates must survive FX DCE and IR constant folding."""

import copy

import pytest
import torch

import nnscaler
from nnscaler import ComputeConfig, parallelize
from nnscaler.parallel import _load_parallel_module_class
from ..launch_torchrun import launch_torchrun
from ..utils import replace_all_device_with, new_empty, raises_with_cause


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


class NestedSource(torch.nn.Module):
    def forward(self, sample):
        table = dict(x=sample['x'], scale=2)
        table.update(sample['source'])
        return sample['x'] * table['scale']


class CopiedUpdate(torch.nn.Module):
    def forward(self, sample):
        table = dict(x=sample['x'], scale=2)
        table.update(sample['nested']['source'], bias=1)
        return sample['x'] * dict(table).get('scale')


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('model_type', [NestedSource, CopiedUpdate])
def test_tensor_bearing_source_keeps_runtime_keys(tmp_path, model_type):
    def sample(**extra):
        source = dict(tensor=torch.ones(2, 4), other=3, **extra)
        if model_type is CopiedUpdate:
            return dict(x=torch.ones(2, 4), nested=dict(source=source))
        return dict(x=torch.ones(2, 4), source=source)

    model = model_type()
    parallelize(model, {'sample': sample()}, 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(model_type, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    for data in (sample(scale=7), sample()):
        torch.testing.assert_close(generated(data), model(data))


class OverrideDefault(torch.nn.Module):
    def forward(self, x, source):
        d = dict(x=x, scale=2)
        d.update(source)
        return x * d['scale']


@replace_all_device_with('cpu', force=True)
def test_dynamic_update_can_override_unseen_key(tmp_path):
    model = OverrideDefault()
    x = torch.ones(2, 4)
    parallelize(model, dict(x=x, source={'other': 3}), 'dp',
                ComputeConfig(1, 1, constant_folding=True), gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(OverrideDefault, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    for source in ({'other': 3, 'scale': 7}, {'other': 11}):
        torch.testing.assert_close(generated(x, source), model(x, source))


class RuntimeKeyUpdate(torch.nn.Module):
    def forward(self, value, name):
        table = dict(x=value, a=2)
        table.update({name: 7})
        return value * table['a']


@replace_all_device_with('cpu', force=True)
def test_update_mapping_key_remains_dynamic(tmp_path):
    model = RuntimeKeyUpdate()
    value = torch.ones(2, 4)
    parallelize(model, dict(value=value, name='a'), 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(RuntimeKeyUpdate, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    for name in ('a', 'b'):
        torch.testing.assert_close(generated(value, name), model(value, name))


class PipelineUpdate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Linear(4, 4, bias=False)
        self.output = torch.nn.Linear(4, 1, bias=False)

    def forward(self, x):
        scale = self.scale(x)
        table = dict(a=x)
        table.update({'a': scale})
        y = table['a']
        return self.output(y).sum()


class RuntimePipelineUpdate(PipelineUpdate):
    def __init__(self, lookup):
        super().__init__()
        self.lookup = lookup

    def forward(self, sample):
        table = dict(a=self.scale(sample['x']))
        if self.lookup == 'keyword':
            table.update(sample['source'], b=0)
        else:
            table.update(sample['source'])
        if self.lookup == 'copy':
            table = dict(table)
        elif self.lookup == 'method_copy':
            table = table.copy()
        value = table.get('a') if self.lookup == 'get' else table['a']
        return self.output(value).sum()


def pipeline_update_policy(graph, cfg):
    from nnscaler.policies import OpPlan, get_pas_ops

    stage = 0
    for node in get_pas_ops(graph):
        lookup = node.signature.endswith('.getitem') and node.input(1) == 'a'
        if lookup or node.get_module_fqn(torch.nn.Linear) == 'output':
            stage = 1
        yield OpPlan(node, stage_id=stage, partition=None)


def pipeline_update_config():
    return ComputeConfig(2, 2, use_end2end=True, constant_folding=True,
                         pas_config={'pipeline_nmicros': 2, 'pipeline_scheduler': '1f1b'})


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('lookup', ['getitem', 'get', 'copy', 'method_copy', 'keyword'])
def test_pipeline_rejects_dynamic_update_hiding_activation(tmp_path, lookup):
    sample = dict(x=torch.ones(2, 4), source={'other': 3})
    with raises_with_cause(ValueError, match=r'Dynamic dict\.update cannot preserve gradients'):
        parallelize(RuntimePipelineUpdate(lookup), {'sample': sample}, pipeline_update_policy,
                    pipeline_update_config(), gen_savedir=tmp_path, load_module=False)


@replace_all_device_with('cpu', force=True)
def test_pipeline_update_transports_tensor_edge(tmp_path):
    from .test_gencode import _gencode_contains

    parallelize(PipelineUpdate(), {'x': torch.ones(2, 4)}, pipeline_update_policy,
                pipeline_update_config(), gen_savedir=tmp_path, load_module=False)
    for rank in (0, 1):
        # Both the forward activation and its gradient must cross the stage boundary.
        for src, dst in [(0, 1), (1, 0)]:
            assert _gencode_contains(tmp_path, PipelineUpdate, rank,
                                     rf'nnscaler\.runtime\.adapter\.move\(.*shape=\(2, 4\).*src={src}, dst={dst}')
        assert not _gencode_contains(tmp_path, PipelineUpdate, rank, r'nnscaler\.runtime\.adapter\.move_object\(')


def _pipeline_update_worker(tmp_path):
    nnscaler.init()
    torch.manual_seed(23)
    source = PipelineUpdate().double()
    eager = copy.deepcopy(source).cuda()
    model = parallelize(source, {'x': torch.ones(2, 4, dtype=torch.float64)}, pipeline_update_policy,
                        pipeline_update_config(), gen_savedir=tmp_path, reuse='override').cuda()
    samples = [torch.arange(8, device='cuda', dtype=torch.float64).reshape(2, 4) + i for i in range(2)]
    expected = [eager(sample) for sample in samples]
    torch.stack(expected).sum().backward()
    torch.testing.assert_close(model.train_step(samples), expected)
    for name, meta in model.fullmap.items():
        expected_grad = eager.get_parameter(meta.orig_name).grad[meta.slicers]
        torch.testing.assert_close(getattr(model, name).grad, expected_grad)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires 2 GPUs')
def test_pipeline_update_gradients_match_eager(tmp_path):
    launch_torchrun(2, _pipeline_update_worker, tmp_path)
