#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

import torch
from types import MethodType
from nnscaler.graph.tracer.operator_patcher import OperatorPatcher


def test_patch_func_or_module():
    op_patcher = OperatorPatcher(True, [])

    # case 1: normal function
    def normal_func(a, b):
        return a + b
    new_func = op_patcher.patch_func_or_module(normal_func)
    assert normal_func == new_func

    def normal_func_with_compare(a, b):
        return a is not b
    new_func = op_patcher.patch_func_or_module(normal_func_with_compare)
    assert normal_func_with_compare != new_func

    # case 2: bound function
    obj = object()
    bound_func = MethodType(normal_func, obj)
    new_func = op_patcher.patch_func_or_module(bound_func)
    assert bound_func == new_func

    obj = object()
    bound_func_with_compare = MethodType(normal_func_with_compare, obj)
    new_func = op_patcher.patch_func_or_module(bound_func)
    assert bound_func_with_compare != new_func

    # case 3: module
    class SimpleModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, x):
            return x
    
    model = SimpleModel()
    orig_forward = model.forward
    model_with_orig_forward = op_patcher.patch_func_or_module(model)
    assert model == model_with_orig_forward and model_with_orig_forward.forward == orig_forward

    class SimpleModelWithCompare(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, x, cp1, cp2):
            if cp1 is cp2:
                return x
            else:
                return x * 2

    model = SimpleModelWithCompare()
    orig_forward = model.forward
    model_with_new_forward = op_patcher.patch_func_or_module(model)
    assert model == model_with_new_forward and model_with_new_forward.forward != orig_forward

    # case 4: module.forward
    model = SimpleModel()
    orig_forward = model.forward
    new_forward = op_patcher.patch_func_or_module(model.forward)
    assert new_forward == orig_forward and not isinstance(new_forward, torch.nn.Module)

    model = SimpleModelWithCompare()
    orig_forward = model.forward
    new_forward = op_patcher.patch_func_or_module(model.forward)
    assert new_forward != orig_forward and not isinstance(new_forward, torch.nn.Module)


def test_patch_cache_keeps_closure_and_name():
    import functools

    def with_scale(scale):
        def decorator(f):
            @functools.wraps(f)
            def wrapper(x):
                return scale if x is not None else None
            return wrapper
        return decorator

    @with_scale(2)
    def func_a(x): pass

    @with_scale(3)
    def func_b(x): pass

    op_patcher = OperatorPatcher(True, [])
    patched = [op_patcher.patch_func_or_module(f) for f in (func_a, func_b, func_a, func_b)]
    # one compile per (code, name): the wrappers share code but are named differently by functools.wraps
    assert len(op_patcher._compiled_codes) == 2
    # closure values are taken from each wrapper instance, not from the cached entry.
    # The patched function cannot run without a tracer, so check the injected globals instead.
    assert [f.__globals__['scale'] for f in patched] == [2, 3, 2, 3]
    assert [f.__name__ for f in patched] == ['func_a', 'func_b', 'func_a', 'func_b']


def test_patch_cache_distinguishes_equal_code_from_different_files(tmp_path):
    import importlib.util

    source = 'def func(x):\n    return x is None\n'
    funcs = []
    for name in ('copy_a', 'copy_b'):
        path = tmp_path / f'{name}.py'
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        funcs.append(module.func)
    # code equality ignores co_filename
    assert funcs[0].__code__ == funcs[1].__code__

    op_patcher = OperatorPatcher(True, [])
    patched = [op_patcher.patch_func_or_module(f) for f in funcs]
    assert [f.__code__.co_filename for f in patched] == [f.__code__.co_filename for f in funcs]
