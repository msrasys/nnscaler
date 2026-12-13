# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
import torch

from nnscaler import ComputeConfig, ModuleStreamRule, parallelize, register_op
from nnscaler.runtime.async_op import AsyncResult, register_async_op
from nnscaler.parallel import _load_parallel_module_class
from nnscaler.runtime.async_op import PendingOp
from nnscaler.runtime.backward import apply_async_backward, capture_async_backward, finish_async_backward
from ..utils import new_empty, replace_all_device_with
from .test_module_streams import Branch, SerialStreams, auxiliary_statistics


class PreparedSin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value):
        ctx.save_for_backward(x)
        ctx.point = capture_async_backward()
        return value

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        if ctx.point is not None:
            ctx.point.record_ready()
        return finish_async_backward(ctx.point, lambda: None, (grad * x.cos(), None))


@register_op('a b -> a b')
def submitted_sin(x):
    return x.sin()


def submit_sin(x):
    with torch.no_grad():
        value = x.sin()
    return AsyncResult(value, lambda: None)


def complete_sin(value, x):
    return apply_async_backward(PreparedSin, x, value)


register_async_op(submitted_sin, submit=submit_sin, complete=complete_sin, supports_backward=True)


class AsyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.side = Branch()

    def forward(self, x):
        main = submitted_sin(x).cos()
        return main + self.side(x)


@register_op('n h -> ?, n h')
def branch_with_metadata(x):
    return x.shape[0], x.square()


@replace_all_device_with('cpu', force=True)
def test_backward_region_can_export_metadata(tmp_path):
    class BranchWithMetadata(torch.nn.Module):
        def forward(self, x):
            return branch_with_metadata(x)

    class Model(AsyncModel):
        def forward(self, x):
            main = submitted_sin(x)
            n, branch = self.side(x)
            return (main + branch) / n

    model = Model()
    model.side = BranchWithMetadata()
    x = torch.randn(4, 8, requires_grad=True)
    rule = ModuleStreamRule('side', stream='default', launch_after='*.submitted_sin', overlap_backward=True)
    parallelize(model, {'x': x}, 'dp', ComputeConfig(1, 1, module_streams=(rule,)),
                gen_savedir=tmp_path, load_module=False)
    generated = new_empty(_load_parallel_module_class(Model, gen_savedir=tmp_path, rank=0), device='cpu')
    expected, actual = model(x), generated(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))


class AsyncNoGradModel(AsyncModel):
    def forward(self, x):
        with torch.no_grad():
            main = submitted_sin(x)
        return main.cos() + self.side(x)


HOOK_ORDER = []


def before_async(module, metadata, inputs, kwargs):
    HOOK_ORDER.append('pre')


def after_async(module, metadata, inputs, kwargs, outputs):
    HOOK_ORDER.append('post')


def test_pending_completion_uses_rebound_input_and_is_single_use():
    x = torch.randn(8, requires_grad=True)
    pending = PendingOp(submitted_sin, (x,), {})
    controlled = x.detach().clone().requires_grad_()
    y = pending.complete(controlled)
    y.sum().backward()
    torch.testing.assert_close(y, x.detach().sin())
    assert x.grad is None
    torch.testing.assert_close(controlled.grad, controlled.detach().cos())
    with pytest.raises(RuntimeError, match='only complete once'):
        pending.complete(x)


@replace_all_device_with('cpu', force=True)
@pytest.mark.parametrize('op', ['attention_dropout', 'randint_like'])
def test_caller_window_does_not_reorder_random_draws(tmp_path, op):
    class RandomBranch(torch.nn.Module):
        def forward(self, x):
            if op == 'randint_like':
                return x * torch.randint_like(x, 0, 2)
            return torch.nn.functional.scaled_dot_product_attention(x, x, x, dropout_p=0.5)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.main = RandomBranch()
            self.side = RandomBranch()

        def forward(self, x):
            a = submitted_sin(x)
            return self.main(a) + self.side(x)

    rule = ModuleStreamRule('side', stream='default', launch_after='*.submitted_sin')
    with pytest.raises(RuntimeError, match='Code generation failed') as error:
        parallelize(Model(), {'x': torch.randn(4, 8, requires_grad=True)}, 'dp',
                    ComputeConfig(1, 1, module_streams=(rule,)), gen_savedir=tmp_path, load_module=False)
    assert 'side includes a mutation or unsupported operation' in str(error.value.__cause__)


@replace_all_device_with('cpu', force=True)
def test_generated_caller_branch_between_async_submission_and_wait(tmp_path, monkeypatch):
    from nnscaler.runtime.backward import apply_async_backward, capture_async_backward, finish_async_backward

    stages = []

    class Prepared(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, value):
            ctx.point = capture_async_backward()
            ctx.save_for_backward(x)
            return value

        @staticmethod
        def backward(ctx, grad):
            x, = ctx.saved_tensors
            result = torch.zeros_like(grad)
            stages.append('submit')

            def wait():
                stages.append('wait')
                result.copy_(grad * x.cos())

            return finish_async_backward(ctx.point, wait, (result, None))

    monkeypatch.setattr(submitted_sin, '_nnscaler_async_op',
                        (submit_sin, lambda value, x: apply_async_backward(Prepared, x, value)))
    model = AsyncModel()
    reference = copy.deepcopy(model)
    rule = ModuleStreamRule('side', stream='default', launch_after='*.submitted_sin',
                            overlap_backward=True, backward_on='*.submitted_sin')
    parallelize(model, {'x': torch.randn(4, 8, requires_grad=True)}, 'dp',
                ComputeConfig(1, 1, module_streams=(rule,)), gen_savedir=tmp_path, load_module=False)
    code = next(tmp_path.rglob('gencode0.py')).read_text()
    assert code.index('_module_streams.submit(') < code.index('torch.nn.functional.linear(') < code.index('.complete(')
    assert 'CallerBackwardWindow(' in code
    assert 'AsyncOperators()' in code and '_module_streams.fork(' not in code
    cls = _load_parallel_module_class(AsyncModel, gen_savedir=tmp_path, rank=0)
    generated = new_empty(cls, device='cpu', init_params=True)
    x = torch.randn(4, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    for parameter in generated.parameters():
        parameter.register_hook(lambda grad: stages.append('shared'))
    # The first side op on a fresh thread shares the wait node's native
    # sequence number. Its parameter gradient must still precede the wait.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: generated(x).square().sum().backward()).result()
    reference(ref_x).square().sum().backward()
    assert stages == ['submit', *(['shared'] * len(list(generated.parameters()))), 'wait']
    torch.testing.assert_close(x.grad, ref_x.grad)
    for name, parameter in generated.named_parameters():
        torch.testing.assert_close(parameter.grad, reference.get_parameter(generated.fullmap[name].orig_name).grad)


@replace_all_device_with('cpu', force=True)
def test_async_hooks_and_grad_context_keep_original_semantics(tmp_path, monkeypatch):
    from nnscaler.policies import pas_dp
    from nnscaler.ir.operator import IRFwOperation

    class LoggedStreams(SerialStreams):
        @contextmanager
        def fork(self, *args, **kwargs):
            HOOK_ORDER.append('side')
            yield

    def submit(x):
        assert not torch.is_grad_enabled()
        HOOK_ORDER.append('submit')
        return submit_sin(x)

    def complete(value, x):
        assert not torch.is_grad_enabled()
        HOOK_ORDER.append('bind')
        return complete_sin(value, x)

    def policy(graph, config):
        for node in graph.select(ntype=IRFwOperation):
            if node.signature.endswith('.submitted_sin'):
                node.pre_hook, node.post_hook = before_async, after_async
        return pas_dp(graph, config)

    monkeypatch.setattr(submitted_sin, '_nnscaler_async_op', (submit, complete))
    monkeypatch.setattr('nnscaler.runtime.stream.ModuleStreams', LoggedStreams)
    model = AsyncNoGradModel()
    reference = copy.deepcopy(model)
    parallelize(model, {'x': torch.randn(4, 8, requires_grad=True)}, policy,
                ComputeConfig(1, 1, module_streams=(ModuleStreamRule(
                    'side', launch_after='*.submitted_sin'),)),
                gen_savedir=tmp_path, load_module=False, instance_name='async_hooks')
    cls = _load_parallel_module_class(AsyncNoGradModel, gen_savedir=tmp_path, rank=0, instance_name='async_hooks')
    generated = new_empty(cls, device='cpu', init_params=True)
    x = torch.randn(4, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    HOOK_ORDER.clear()
    result = generated(x)
    assert HOOK_ORDER == ['pre', 'submit', 'side', 'bind', 'post']
    expected = reference(ref_x)
    result.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(x.grad, ref_x.grad)


@replace_all_device_with('cpu', force=True)
def test_unmanaged_streams_still_enable_executor_tracking(tmp_path):
    class Mixed(AsyncModel):
        def forward(self, data):
            return auxiliary_statistics(super().forward(data)).sum()

    parallelize(Mixed(), {'data': torch.randn(4, 8)}, 'data',
                ComputeConfig(1, 1, use_end2end=True,
                              module_streams=(ModuleStreamRule('side', launch_after='*.submitted_sin'),),
                              multi_stream_ops=('*.auxiliary_statistics',)),
                gen_savedir=tmp_path, load_module=False)
    code = next(tmp_path.rglob('gencode0.py')).read_text()
    assert 'track_stream_inputs = True' in code and 'track_stream=True' in code


@replace_all_device_with('cpu', force=True)
def test_backward_after_requires_async_binding_protocol(tmp_path):
    from .test_module_streams import ForkModel

    with pytest.raises(RuntimeError, match='Code generation failed') as error:
        parallelize(ForkModel(), {'x': torch.randn(4, 8)}, 'dp',
                    ComputeConfig(1, 1, module_streams=(ModuleStreamRule(
                        'side', stream='default', launch_after='torch.sin', overlap_backward=True),)),
                    gen_savedir=tmp_path, load_module=False)
    assert 'registered async operator' in str(error.value.__cause__)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_generated_async_binding_cuda_with_live_forwards(tmp_path):
    import torch.distributed as dist
    import nnscaler

    dist.init_process_group('nccl', init_method=f'file://{tmp_path}/pg', rank=0, world_size=1)
    try:
        nnscaler.init()
        model = AsyncModel().cuda()
        reference = copy.deepcopy(model)
        generated = parallelize(
            model, {'x': torch.randn(4, 8, device='cuda', requires_grad=True)}, 'dp',
            ComputeConfig(1, 1, module_streams=(ModuleStreamRule(
                'side', stream='default', launch_after='*.submitted_sin', overlap_backward=True),)),
            gen_savedir=tmp_path, instance_name='cuda_async_submit')
        inputs = [torch.randn(4, 8, device='cuda', requires_grad=True) for _ in range(3)]
        references = [x.detach().clone().requires_grad_() for x in inputs]
        actual = [generated(x) for x in inputs]
        expected = [reference(x) for x in references]
        sum(x.square().sum() for x in actual).backward()
        sum(x.square().sum() for x in expected).backward()
        generated.sync_grad()
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y)
        for x, y in zip(inputs, references):
            torch.testing.assert_close(x.grad, y.grad)
        for name, parameter in generated.named_parameters():
            torch.testing.assert_close(parameter.grad, reference.get_parameter(generated.fullmap[name].orig_name).grad)
    finally:
        nnscaler.uninit()
        if dist.is_initialized():
            dist.destroy_process_group()


@replace_all_device_with('cpu', force=True)
def test_backward_window_rejects_forward_only_backend_at_codegen(tmp_path, monkeypatch):
    from nnscaler.runtime.async_op import _operators
    monkeypatch.setitem(_operators, f'{submitted_sin.__module__}.{submitted_sin.__name__}', (False, 1))
    rule = ModuleStreamRule('side', stream='default', launch_after='*.submitted_sin',
                            overlap_backward=True, backward_on='*.submitted_sin')
    with pytest.raises(RuntimeError, match='Code generation failed') as error:
        parallelize(AsyncModel(), {'x': torch.randn(4, 8, requires_grad=True)}, 'dp',
                    ComputeConfig(1, 1, module_streams=(rule,)), gen_savedir=tmp_path, load_module=False)
    assert 'supports_backward=True' in str(error.value.__cause__)


@replace_all_device_with('cpu', force=True)
def test_cached_backend_checks_only_required_abi_and_phases(tmp_path, monkeypatch):
    from nnscaler.parallel import ReuseType
    from nnscaler.runtime.async_op import _operators

    signature = f'{submitted_sin.__module__}.{submitted_sin.__name__}'
    rule = ModuleStreamRule('side', stream='default', launch_after='*.submitted_sin')
    config = ComputeConfig(1, 1, module_streams=(rule,))
    model = AsyncModel()
    kwargs = dict(gen_savedir=tmp_path, instance_name='backend_manifest', load_module=False)

    def generate(reuse):
        parallelize(model, {'x': torch.ones(4, 8)}, 'dp', config, reuse=reuse, **kwargs)

    generate(ReuseType.OVERRIDE)
    path, = tmp_path.rglob('gencode0.py')
    old = path.read_bytes()
    monkeypatch.setitem(_operators, signature, (False, 1))
    generate(ReuseType.MATCH)
    assert path.read_bytes() == old  # The backward capability is unused.

    monkeypatch.setitem(_operators, signature, (True, 2))
    with pytest.raises(RuntimeError, match='Code generation failed') as exc:
        generate(ReuseType.MATCH)
    assert 'registered backend' in str(exc.value.__cause__)
    generate(ReuseType.MOO)
    assert path.read_bytes() != old
    def load():
        return _load_parallel_module_class(AsyncModel, gen_savedir=tmp_path, instance_name='backend_manifest', rank=0)

    monkeypatch.delitem(_operators, signature)
    with pytest.raises(ValueError, match='registered backend'):
        load()
    monkeypatch.setitem(_operators, signature, (False, 2))
    load()
    monkeypatch.delitem(_operators, signature)
    with pytest.raises(ValueError, match='registered backend'):
        load()  # importlib has already cached the module.
