"""Trace static dictionary writes without freezing their values or hiding tensor edges."""

import copy

import pytest
import torch

import nnscaler
from nnscaler import ComputeConfig, parallelize
from nnscaler.parallel import _load_parallel_module_class
from ..launch_torchrun import launch_torchrun
from ..utils import replace_all_device_with, new_empty, raises_with_cause


class AttentionKwargs(torch.nn.Module):
    def forward(self, sample):
        options = dict(causal=True, max_seqlen_q=sample['default'])
        before = options['max_seqlen_q']
        result = options.update(max_seqlen_q=sample['query'], max_seqlen_k=sample['key'])
        assert result is None
        return sample['tokens'] * before + options['max_seqlen_q'] - options['max_seqlen_k']


class KeywordEntries(torch.nn.Module):
    def forward(self, sample):
        # Keywords sharing names with lowering parameters are still plain dict entries.
        options = dict(signature=sample['default'])
        result = options.update(mapping=sample['query'])
        return sample['tokens'] * options['signature'] + options['mapping'], result


@replace_all_device_with('cpu', force=True)
def test_update_keyword_entries_and_none_result(tmp_path):
    example = dict(tokens=torch.ones(2, 4), default=2, query=8)
    parallelize(KeywordEntries(), {'sample': example}, 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(KeywordEntries, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    sample = dict(tokens=torch.ones(2, 4), default=3, query=16)
    actual, result = generated(sample)
    torch.testing.assert_close(actual, KeywordEntries()(sample)[0])
    assert result is None


@replace_all_device_with('cpu', force=True)
def test_update_preserves_runtime_values(tmp_path):
    model = AttentionKwargs()
    example = dict(tokens=torch.ones(2, 4), default=2, query=8, key=4)
    parallelize(model, {'sample': example}, 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    cls = _load_parallel_module_class(AttentionKwargs, gen_savedir=tmp_path, rank=0)
    generated = new_empty(cls, device='cpu', init_params=True)
    sample = dict(tokens=torch.ones(2, 4), default=3, query=16, key=7)
    torch.testing.assert_close(generated(sample), model(sample))


class RuntimeUpdate(torch.nn.Module):
    def __init__(self, source_kind):
        super().__init__()
        self.source_kind = source_kind

    def forward(self, sample):
        table = dict(value=sample['tokens'], scale=2)
        if self.source_kind == 'mapping':
            table.update(sample['source'])
        elif self.source_kind == 'key':
            table.update({sample['name']: 7})
        elif self.source_kind == 'tuple_key':
            table.update({('prefix', sample['name']): 7})
        else:
            table.update([(sample['name'], 7)])
        return table['value'] * table['scale']


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('source_kind', ['mapping', 'key', 'tuple_key', 'pair_key'])
def test_reject_runtime_update_keys(tmp_path, source_kind):
    sample = dict(tokens=torch.ones(2, 4), source={'other': 3}, name='scale')
    with raises_with_cause(ValueError, match=r'requires statically known keys'):
        parallelize(RuntimeUpdate(source_kind), {'sample': sample}, 'dp', ComputeConfig(1, 1),
                    gen_savedir=tmp_path, load_module=False)


class TensorUpdate(torch.nn.Module):
    def forward(self, x, scale, bias):
        data = dict(scale=x, bias=bias)
        alias = data
        before = x * data['scale']
        alias.update([('scale', scale), ('bias', scale)], bias=bias)
        return before + x * data['scale'] + data['bias']


@replace_all_device_with('cpu', force=True)
def test_updates_change_tensor_gradients_and_preserve_aliases(tmp_path):
    model = TensorUpdate()

    def inputs(*values):
        return {name: torch.full((2, 4), value, requires_grad=True)
                for name, value in zip(('x', 'scale', 'bias'), values)}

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


class InputUpdate(torch.nn.Module):
    def forward(self, x, ctx):
        ctx.update(scale=ctx['m'] + 1)
        return x * ctx['scale']


class CopyInput(torch.nn.Module):
    def forward(self, x, ctx):
        copied = dict(ctx)
        copied['plan'] = 1
        return x * copied['m'] + copied['t'].sum() + copied['plan']


class CopyNested(torch.nn.Module):
    def forward(self, sample):
        copied = dict(sample['ctx'])
        copied['plan'] = sample['plan']
        return sample['x'] * copied['m'] + copied['t'].sum() + copied['plan']


class CopyInputWithKeywords(torch.nn.Module):
    def forward(self, x, ctx):
        # Keywords sharing names with IRPyFunc parameters are still dict entries.
        copied = dict(ctx, signature=2, inputs=3, constant_foldable=4)
        return x * copied['m'] + copied['signature'] + copied['inputs'] + copied['constant_foldable']


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('model_type, make_inputs', [
    (InputUpdate, lambda v: dict(x=torch.ones(2), ctx={'m': v})),
    (CopyInput, lambda v: dict(x=torch.ones(2), ctx={'m': v, 't': torch.full((2,), v)})),
    (CopyNested, lambda v: dict(sample=dict(x=torch.ones(2), ctx={'m': v, 't': torch.full((2,), v)}, plan=v))),
    (CopyInputWithKeywords, lambda v: dict(x=torch.ones(2), ctx={'m': v})),
])
def test_dict_copies_and_input_updates_follow_runtime_values(tmp_path, model_type, make_inputs):
    parallelize(model_type(), make_inputs(3.), 'dp', ComputeConfig(1, 1, constant_folding=True),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(model_type, gen_savedir=tmp_path, rank=0),
                          device='cpu', init_params=True)
    actual_inputs, expected_inputs = make_inputs(7.), make_inputs(7.)
    torch.testing.assert_close(generated(**actual_inputs), model_type()(**expected_inputs))
    # An update of an input dict must stay visible to the caller.
    torch.testing.assert_close(actual_inputs, expected_inputs)
