#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from dataclasses import replace
from pathlib import Path
from typing import Callable

import pytest
import torch

import nnscaler
from nnscaler.cli.trainer_args import (
    load_type, ComputeConfig, OptimizerConfig, OptionalComputeConfig, OptionalReducerConfig, TrainerArgs,
    _resolve_precision, _to_precision, _get_tensor_dtype,
    _deserialize_int_or_dict_of_ints,
)
from nnscaler.runtime.utils import set_grad_dtype, get_grad_dtype


def test_load_type():
    assert load_type(int) == int
    assert load_type('int') == int
    assert load_type(int.to_bytes) == int.to_bytes
    assert load_type('int.to_bytes') == int.to_bytes
    assert load_type('nnscaler.cli.trainer_args.TrainerArgs') == nnscaler.cli.trainer_args.TrainerArgs
    assert load_type('nnscaler.cli.trainer_args.TrainerArgs.from_cli') == nnscaler.cli.trainer_args.TrainerArgs.from_cli

    with pytest.raises(RuntimeError):
        load_type('not_exist_name')

    with pytest.raises(RuntimeError):
        load_type('not_exist_namespace.not_exist_name')

    with pytest.raises(RuntimeError):
        load_type('nnscaler.not_exist_name')

    with pytest.raises(RuntimeError):
        load_type('nnscaler.cli.trainer_args.TrainerArgs.not_exist_name')


def test_compute_config_merge():
    cc = ComputeConfig(1, 2, constant_folding=True, use_end2end=True, use_zero=True)
    occ = OptionalComputeConfig(constant_folding=False, use_zero=False)
    rcc = occ.resolve(cc)
    assert rcc == ComputeConfig(1, 2, constant_folding=False, use_end2end=False)

    occ2 = OptionalComputeConfig(zero_ngroups=-1)
    with pytest.raises(ValueError):
        occ2.resolve(cc)


def test_optional_reducer_config_resolve_preserves_base_values():
    cc = ComputeConfig(
        1, 2,
        constant_folding=True,
        use_end2end=True,
        use_zero=True,
        use_async_reducer=True,
        reducer_bucket_cap_mb=8.0,
        reducer_none_grad=True,
    )

    rcc = OptionalReducerConfig().resolve(cc)

    assert rcc.constant_folding is True
    assert rcc.use_zero == 1
    assert rcc.use_async_reducer is True
    assert rcc.reducer_bucket_cap_mb == 8.0
    assert rcc.reducer_none_grad is True
    assert rcc.use_end2end is False
    assert cc.use_end2end is True


def test_optional_reducer_config_resolve_applies_kwargs():
    cc = ComputeConfig(
        1, 2,
        use_end2end=True,
        use_async_reducer=True,
        reducer_bucket_cap_mb=8.0,
    )

    rcc = OptionalReducerConfig().resolve(
        cc,
        use_async_reducer=False,
        reducer_bucket_cap_mb=0.0,
        reducer_none_grad=False,
    )

    assert rcc.use_async_reducer is False
    assert rcc.reducer_bucket_cap_mb == 0.0
    assert rcc.reducer_none_grad is False


def test_optional_reducer_config_resolve_explicit_values_override_kwargs():
    cc = ComputeConfig(1, 2, use_end2end=True)
    config = OptionalReducerConfig(
        use_async_reducer=True,
        reducer_bucket_cap_mb=4.0,
        reducer_none_grad=True,
    )

    rcc = config.resolve(
        cc,
        use_async_reducer=False,
        reducer_bucket_cap_mb=0.0,
        reducer_none_grad=False,
    )

    assert rcc.use_async_reducer is True
    assert rcc.reducer_bucket_cap_mb == 4.0
    assert rcc.reducer_none_grad is True


def test_optional_reducer_config_resolve_always_disables_end2end():
    cc = ComputeConfig(1, 2, use_end2end=True)

    rcc = OptionalReducerConfig().resolve(cc, use_end2end=True)

    assert rcc.use_end2end is False


def test_arg_merge_resolve():
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    args = TrainerArgs.from_cli(['-f', config_path,
        '--vars.dim', '22',
        '--vars.hello', '$(compute_config.plan_ngpus)',
        '--global_batch_size!',
        '--vars.vr_0', '$$(vars.dim)',
        '--vars.vr_1', '$$x',
        '--vars.vr_3', '$$!(vars.dim)',
        '--vars.vr_4', '$$!y',
    ])
    assert args.vars['vr_0'] == '$(vars.dim)'
    assert args.vars['vr_1'] == '$$x'
    assert args.vars['vr_3'] == '$$!(vars.dim)'
    assert args.vars['vr_4'] == '$$!y'
    assert args.vars['dim'] == 22
    assert args.dataset.train_args['dim'] == 22
    assert args.dataset.val_args['dim'] == 22
    assert args.vars['hello'] == args.compute_config.plan_ngpus


@pytest.mark.parametrize('gen_max_workers', [1.5, '2'])
def test_gen_max_workers_type(gen_max_workers):
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    args = TrainerArgs.from_cli([
        '-f', config_path,
        '--compute_config.plan_ngpus', '1',
        '--compute_config.runtime_ngpus', '1',
    ])

    with pytest.raises(TypeError, match='gen_max_workers must be an int'):
        replace(args, gen_max_workers=gen_max_workers)



def gen_instance_name(stem):
    return f'instance_{stem}'


def test_dyn_str_config():
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    args = TrainerArgs.from_cli(['-f', config_path,
        '--instance_name.__type', 'tests.cli.test_train_args.gen_instance_name',
        '--instance_name.stem', 'p$(compute_config.plan_ngpus)',
        '--compute_config.plan_ngpus', '1',
        '--global_batch_size!',
    ])
    assert args.instance_name == 'instance_p1'


@pytest.mark.parametrize(('value', 'expected'), [
    (4, 4),
    ('4', 4),
    ({0: 2, '5': '4'}, {0: 2, 5: 4}),
    ('{0: 2, "5": "4"}', {0: 2, 5: 4}),
    ({'__value_type': 'int', 'value': '4'}, 4),
])
def test_deserialize_int_or_dict_of_ints(value, expected):
    assert _deserialize_int_or_dict_of_ints(value) == expected


@pytest.mark.parametrize('cli_args', [
    ['--global_batch_size', '0'],
    ['--global_batch_size', '-1'],
    ['--global_batch_size', '{}'],
    ['--global_batch_size', '{0: 8, 5: 0}'],
    ['--global_batch_size!', '--grad_accumulation_steps', '0'],
    ['--global_batch_size!', '--grad_accumulation_steps', '{}'],
    ['--global_batch_size!', '--grad_accumulation_steps', '{0: 2, 5: -1}'],
])
def test_batch_size_config_must_be_positive(cli_args):
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    with pytest.raises(ValueError, match='must (not be empty|be positive)|values must be positive'):
        TrainerArgs.from_cli(['-f', config_path, *cli_args])


def _normalize_param_clss_fn(param_clss_fn: Callable):
    trainer_args = object.__new__(TrainerArgs)
    optimizer_config = OptimizerConfig(param_clss_fn=param_clss_fn)
    return trainer_args, optimizer_config.get_normalized_param_clss_fn(trainer_args)


def test_normalize_param_clss_fn_preserves_legacy_callback():
    def param_clss_fn(value):
        return value, 'legacy'

    _, normalized = _normalize_param_clss_fn(param_clss_fn)

    assert normalized('weight') == ('weight', 'legacy')


def test_normalize_param_clss_fn_passes_trainer_args():
    def param_clss_fn(context, value):
        return context, value

    trainer_args, normalized = _normalize_param_clss_fn(param_clss_fn)

    assert normalized('weight') == (trainer_args, 'weight')


def test_normalize_param_clss_fn_uses_parameter_count():
    def param_clss_fn(context, value=None):
        return context, value

    trainer_args, normalized = _normalize_param_clss_fn(param_clss_fn)

    assert normalized('weight') == (trainer_args, 'weight')


def test_normalize_param_clss_fn_rejects_invalid_signature():
    def param_clss_fn():
        return None

    with pytest.raises(TypeError, match='must accept either'):
        _normalize_param_clss_fn(param_clss_fn)


@pytest.mark.parametrize('param_clss_fn', [
    lambda trainer_args, **kwargs: None,
    lambda trainer_args, *, parameter_name: None,
])
def test_normalize_param_clss_fn_rejects_unbindable_signature(param_clss_fn):
    with pytest.raises(TypeError, match='must accept either'):
        _normalize_param_clss_fn(param_clss_fn)


def test_normalize_param_clss_fn_preserves_callback_type_error():
    def param_clss_fn(context, value):
        raise TypeError('callback failure')

    _, normalized = _normalize_param_clss_fn(param_clss_fn)

    with pytest.raises(TypeError, match='callback failure'):
        normalized('weight')


# --- grad dtype tests ---

def test_resolve_precision_default_grad_none():
    """Default precision 'none' sets grad to None dtype."""
    p = _resolve_precision('none')
    assert p['grad'] == 'none'
    assert _get_tensor_dtype(p, 'grad') is None


def test_resolve_precision_string_sets_grad():
    """String precision 'bf16' applies to all tensor types except grad."""
    p = _resolve_precision('bf16')
    assert p['grad'] == 'none'
    assert all(p[t] == 'bf16' for t in p if t != 'grad')
    assert _get_tensor_dtype(p, 'grad') is None


@pytest.mark.skipif(torch.__version__ < (2, 10), reason='requires torch >= 2.10 for grad_dtype support')
def test_resolve_precision_dict_with_grad():
    """Dict precision with explicit grad key."""
    p = _resolve_precision({'pbi': 'bf16', 'grad': 'fp32'})
    assert _get_tensor_dtype(p, 'grad') == torch.float32
    assert _get_tensor_dtype(p, 'param') == torch.bfloat16
    assert _get_tensor_dtype(p, 'input') == torch.bfloat16

    p = _resolve_precision({'pi': 'bf16', 'grad': 'fp32', 'i': 'fp32'})
    assert _get_tensor_dtype(p, 'grad') == torch.float32
    assert _get_tensor_dtype(p, 'input') == torch.float32
    assert _get_tensor_dtype(p, 'param') == torch.bfloat16
    assert _get_tensor_dtype(p, 'buffer') is None

    p = _resolve_precision({'pi': 'bf16', 'gi': 'fp32'})
    assert _get_tensor_dtype(p, 'grad') == torch.float32
    assert _get_tensor_dtype(p, 'input') == torch.float32
    assert _get_tensor_dtype(p, 'param') == torch.bfloat16
    assert _get_tensor_dtype(p, 'buffer') is None


def test_resolve_precision_dict_missing_grad():
    """Dict precision without grad key defaults to 'none'."""
    p = _resolve_precision({'param': 'bf16', 'buffer': 'bf16'})
    assert p['grad'] == 'none'
    assert _get_tensor_dtype(p, 'grad') is None

    assert p['input'] == 'none'
    assert _get_tensor_dtype(p, 'input') is None


def test_set_get_grad_dtype_on_param():
    """set_grad_dtype/get_grad_dtype on a single parameter."""
    p = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    assert get_grad_dtype(p) == torch.bfloat16  # default: same as param dtype
    if torch.__version__ < (2, 10):
        with pytest.raises(RuntimeError):
            set_grad_dtype(p, torch.float32)  # grad dtype must be same as param dtype prior to 2.10
    else:
        set_grad_dtype(p, torch.float32)
        assert get_grad_dtype(p) == torch.float32


def test_set_grad_dtype_none_is_noop():
    """set_grad_dtype with None should be a no-op."""
    p = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    set_grad_dtype(p, None)
    assert get_grad_dtype(p) == torch.bfloat16


def test_set_grad_dtype_on_module():
    """set_grad_dtype on a module sets grad_dtype for all trainable parameters."""
    m = torch.nn.Linear(4, 4).to(torch.bfloat16)
    if torch.__version__ < (2, 10):
        with pytest.raises(RuntimeError):
            set_grad_dtype(m, torch.float32)  # grad dtype must be same as param dtype prior to 2.10
    else:
        set_grad_dtype(m, torch.float32)
        for p in m.parameters():
            if p.requires_grad:
                assert get_grad_dtype(p) == torch.float32


@pytest.mark.skipif(torch.__version__ < (2, 10), reason="grad dtype must be same as param dtype prior to PyTorch 2.10")
def test_to_precision_sets_grad_dtype():
    """_to_precision with grad precision sets grad_dtype on module parameters."""
    m = torch.nn.Linear(4, 4)
    precision = _resolve_precision({'param': 'bf16', 'buffer': 'bf16', 'input': 'bf16', 'grad': 'fp32'})
    m = _to_precision(m, precision)
    for p in m.parameters():
        if p.requires_grad:
            assert p.dtype == torch.bfloat16
            assert get_grad_dtype(p) == torch.float32


def test_to_precision_no_grad_precision():
    """_to_precision without grad precision leaves grad_dtype as param dtype."""
    m = torch.nn.Linear(4, 4)
    precision = _resolve_precision({'param': 'bf16', 'buffer': 'bf16', 'input': 'bf16'})
    m = _to_precision(m, precision)
    for p in m.parameters():
        if p.requires_grad:
            assert p.dtype == torch.bfloat16
            assert get_grad_dtype(p) == torch.bfloat16


@pytest.mark.skipif(torch.__version__ < (2, 10), reason="grad dtype must be same as param dtype prior to PyTorch 2.10")
def test_trainer_args_precision_with_grad():
    """TrainerArgs with precision dict containing grad key."""
    config_path = str(Path(__file__).with_name('trainer_args.yaml').resolve())
    args = TrainerArgs.from_cli([
        '-f', config_path,
        '--precision.param', 'bf16',
        '--precision.buffer', 'bf16',
        '--precision.input', 'bf16',
        '--precision.grad', 'fp32',
        '--global_batch_size!',
    ])
    assert args.grad_dtype == torch.float32
    assert args.param_dtype == torch.bfloat16
    assert args.buffer_dtype == torch.bfloat16


def test_pipeline_comm_default_and_submodule_overrides():
    from nnscaler.flags import CompileFlag
    from nnscaler.parallel import _compile_flags

    default = ComputeConfig(1, 1)
    assert default.use_async_comm is True
    assert default.use_async_reducer is False
    assert OptionalComputeConfig().resolve(default).use_async_comm is True
    sync = OptionalComputeConfig(use_async_comm=False).resolve(default)
    assert sync.use_async_comm is False
    assert OptionalComputeConfig().resolve(sync).use_async_comm is False
    with _compile_flags(default):
        assert CompileFlag.async_comm is True
        with _compile_flags(sync):
            assert CompileFlag.async_comm is False
        assert CompileFlag.async_comm is True


@pytest.mark.parametrize('as_object', [False, True])
@pytest.mark.parametrize('saved', [False, True, None])
def test_pipeline_comm_saved_config(tmp_path, as_object, saved):
    from dataclasses import asdict

    cfg = ComputeConfig(1, 1, use_async_comm=saved is True)
    fields = asdict(cfg)
    if saved is None:
        del fields['use_async_comm']
        del vars(cfg)['use_async_comm']
    path = tmp_path / 'compute_config.pt'
    torch.save(cfg if as_object else fields, path)
    loaded = ComputeConfig.safe_load_from_file(path, return_none_on_error=False)
    assert loaded.use_async_comm is (saved is True)
    assert ComputeConfig.safe_equals(loaded, ComputeConfig(1, 1)) is (saved is True)


@pytest.mark.parametrize('saved', [False, True, None])
def test_saved_pipeline_comm_in_checkpoint_metadata(saved):
    from dataclasses import asdict
    from nnscaler.parallel import OptimizerExtraState
    from nnscaler.runtime.module import ParallelModuleConfig

    fields = asdict(ComputeConfig(1, 1, use_async_comm=saved is True))
    if saved is None:
        del fields['use_async_comm']
    module = ParallelModuleConfig(0, fields, {}, {}, [])
    optimizer = OptimizerExtraState(0, 'AdamW', {}, {'model': fields})
    assert module.compute_config.use_async_comm is (saved is True)
    assert optimizer.parallel_module_configs['model'].use_async_comm is (saved is True)
