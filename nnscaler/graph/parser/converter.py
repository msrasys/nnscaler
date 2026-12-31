#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Any, Dict, Union
import importlib
import logging
from pathlib import Path
import operator
import threading
import warnings

from nnscaler.ir.tensor import IRFullTensor
from nnscaler.graph.parser.register import CustomizedOps
from nnscaler.graph import IRGraph
from nnscaler.flags import CompileFlag

from nnscaler.graph.parser import AttrSaveLevel, parse_fx_module
from nnscaler.graph.tracer import concrete_trace
from nnscaler.graph.tracer.wrap_utils import Location, is_autograd_apply, LeafWrapInfo
from nnscaler.graph.tracer.torch_fx_patcher import side_effectful_inplace_ops
from nnscaler.utils import load_type

import nnscaler.runtime.function as cube_rt_function

import torch
import torch.fx
from torch.autograd.graph import saved_tensors_hooks

_logger = logging.getLogger(__name__)


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A296 [violated] A registered op that passes the 'resolves to its registered runtime function'
#   check is traced as a call_function of that runtime function
def _customized_leaf_functions() -> Dict[Any, LeafWrapInfo]:
    leaf_functions = {}
    for signature, runtime_fn in CustomizedOps.kOpRuntime.items():
        if is_autograd_apply(runtime_fn):
            continue

        leaf_info = leaf_functions.get(runtime_fn)
        if leaf_info is None:
            leaf_info = LeafWrapInfo([], True, None, replace_traced_code=False)
            leaf_functions[runtime_fn] = leaf_info
        leaf_info.replacement = CustomizedOps.kOpFakeRuntime.get(signature)

        # find the location of the function in its namespace
        # Note if a function has multiple aliases
        # we will add all locations to the extra_locs of the leaf info
        namespace_name, attr_name = signature.rsplit('.', 1)
        try:
            namespace = importlib.import_module(namespace_name)
        except ModuleNotFoundError:
            # when namespace is not a module, it might be a class/variable/etc
            namespace = load_type(namespace_name)
        if getattr(namespace, attr_name, None) is not runtime_fn:
            raise RuntimeError(
                f"Registered operator {signature} no longer resolves to its registered runtime function"
            )
        leaf_info.extra_locs.append(Location(namespace, attr_name))
    return leaf_functions


class no_save_tensor_hook(saved_tensors_hooks):
    """skip saving tensors for backward since tracer only traces forward"""
    def __init__(self):
        def pack(x):
            return (x.shape, x.dtype, x.device)
        def unpack(x):
            # in pytorch 2.4.0-, torch.compile will call backward when tracing graph
            if torch.__version__ < (2, 4, 0):
                return torch.empty(x[0], dtype=x[1], device=x[2])
            raise RuntimeError("not expecting backward to be called on this tensor")
        super().__init__(pack, unpack)


# nnhunt assertions (written by LLM testing agents for this commit; see nnhunt/ASSERTIONS.md):
# - A35 [violated] After an in-place op, every later reader of any tensor that aliases the written
#   storage reads the in-place op's output
# - A80 [violated] Every later reader of the written storage is rewired to the in-place op's output
# - A90 [violated] A later read of a buffer after an in-place update of that buffer depends (in the
#   IR) on the update's output
# - A194 [violated] Redirecting later uses of an operator.i* operand to the op output is only valid
#   when the operand is mutable (tensor/list); for int/float/tuple the alias keeps the old value
# - A196 [violated] After an in-place write through a view, later readers of the base tensor see the
#   write
# - A211 [violated] Views created before an in-place write on their base observe the write
# - A217 [violated] The rewrite runs for every in-place method whose first argument is a tensor.
# - A224 [violated] After the rewrite, every later read of the written storage uses the in-place
#   op's output.
# - A242 [violated] After x = base[...]; x.op_(), every later reader of base depends on the in-place
#   node in the IR
# - A365 [violated] Every later reader of a tensor written in place depends on the in-place op's
#   output
# - A476 [held] After an in-place op on a lookup result, later uses of the same Python variable read
#   the in-place op's output, not the lookup
# - A491 [violated] After an in-place write, every later reader of any alias of the written storage
#   reads the written value
# - A503 [violated] Every read of a buffer after an in-place Tensor-method update of that buffer
#   depends, in the IR, on the update's SSA output
def _rewrite_inplace_ops(traced_model: torch.fx.GraphModule):
    """Rewrite inplace ops to use its outputs so we can track them in IRGraph

    x.add_(y)           =>  x = x.add_(y)
    operator.iadd(x, y) =>  x = operator.iadd(x, y)
    x += y              =>  x += y # no change

    Args:
        traced_model (torch.fx.GraphModule): fx graph to be modified
    """
    done_nodes = set()
    for n in traced_model.graph.nodes:
        done_nodes.add(n)
        # inplace operator on torch.Tensor has the pattern: first arg is tensor + "call_method" + method name end with single "_"
        if (
            (n.op == "call_method" and n.target.endswith("_") and not n.target.endswith("__"))
            and n.args[0].meta.get('type', None) == torch.Tensor
        ) or (n.op == "call_function" and n.target in side_effectful_inplace_ops):
            # setitem is a special inplace operator that returns None instead of the first modified argument,
            # to make it align with SSA format, we use cube runtime function to return the first argument
            if n.op == "call_function" and n.target == operator.setitem:
                n.target = cube_rt_function.setitem
            n.args[0].replace_all_uses_with(n, delete_user_cb=lambda node: not node in done_nodes)
    # we can't recompile
    # it will raise error if we have autograd, customized op, etc.
    # The good part is we don't need to generate python code
    # we will use the fx graph directly
    # traced_model.recompile()


def to_fx_graph(model: torch.nn.Module, dummy_input) -> torch.fx.GraphModule:
    """
    Convert torch.nn.Module based model into torch.fx.GraphModule
    Args:
        model (torch.nn.Module): single-device model description
        dummy_input (Dict[str, Any]):
            dummy input of model, the keys are the names of forward arguments.
    Returns:
        torch.fx.GraphModule representation of model
    """
    # get user registered functions, and treat them as leaf functions
    # torch function/operators/builtins/... are automatically handled as leaf functions by concrete trace
    # filter out torch.autograd.Function.apply as concrete trace already treats them as leaf function
    leaf_functions = _customized_leaf_functions()

    # importlib functions
    # currently only import_module is handled in the code
    leaf_functions.update({
        func: LeafWrapInfo([Location(importlib, func.__name__)], False, None)
        for func in [importlib.import_module]
    })

    # get cube runtime functions
    cube_rt_funcs = [
        cube_rt_function.anchor,
        cube_rt_function.ifexpr,
        cube_rt_function.fold_constant,
        cube_rt_function.identity,
        cube_rt_function.multiref,
    ]
    leaf_functions.update({
        func: LeafWrapInfo([Location(cube_rt_function, func.__name__)], True, None)
        for func in cube_rt_funcs
    })

    # keep all leaf functions in the graph (even if leaf functions have no return value)
    # Please note the result graph is not always DAG, and can have outliers.
    dce_ignored_funcs = set(leaf_functions)

    with no_save_tensor_hook(), warnings.catch_warnings():
        # ignore the warning from fx about get_attr
        warnings.filterwarnings("ignore", message=
            ".*does not reference an nn.Module, nn.Parameter, or buffer, which is what 'get_attr' Nodes typically target"
        )
        current_thread = threading.current_thread()
        other_threads = [
            f'{thread.name} (type={type(thread).__module__}.{type(thread).__qualname__}, '
            f'ident={thread.ident}, daemon={thread.daemon})'
            for thread in threading.enumerate()
            if thread is not current_thread and thread.is_alive()
        ]
        if other_threads:
            _logger.warning(
                'Other live Python threads detected before concrete_trace: %s. '
                'Tracing temporarily patches process-wide functions; concurrent Python execution '
                'may interfere with tracing and produce an incorrect graph.',
                '; '.join(other_threads),
            )
        traced_model = concrete_trace(
            model,
            dummy_input,
            use_operator_patch=True,
            autowrap_leaf_function=leaf_functions,
            dce_ignored_function=dce_ignored_funcs,
            strategy=CompileFlag.trace_strategy,
            record_frames=not CompileFlag.disable_code_line_info,
        )
    _rewrite_inplace_ops(traced_model)
    return traced_model


def to_ir_graph(
    traced_model: torch.fx.GraphModule,
    dummy_input: Dict[str, Any],
    attr_savedir: Union[str, Path],
    constant_folding: bool = True,
    *,
    save_level: AttrSaveLevel = AttrSaveLevel.ALL,
) -> IRGraph:
    """Convert torch.fx.GraphModule based model into IRGraph

    Args:
        traced_model (torch.fx.GraphModule): single-device model description in fx format
        dummy_input (Dict[str, Any]):
            dummy input of model, the keys are the names of forward arguments.
        constant_folding (bool):
            whether to enable constant folding. Default True.
        attr_savedir (Union[str, Path]): directory to save content (attribtes)
        save_level (AttrSaveLevel): attribute files to save; defaults to ALL.

    Returns:
        IRGraph: IRGraph of model
    """
    _logger.info(f"constant folding {'enabled' if constant_folding else 'disabled'} to parse graph")

    with no_save_tensor_hook():
        inputs, nodes, outputs = parse_fx_module(
            traced_model, dummy_input,
            attr_savedir=attr_savedir,
            constant_folding=constant_folding,
            save_level=save_level,
        )
    module_name = traced_model.__class__.__name__

    graph = IRGraph.from_logic_graph(nodes, inputs, outputs, module_name)
    return graph


def convert_model(
    model: torch.nn.Module,
    dummy_input: Dict[str, Any],
    attr_savedir: Union[str, Path],
    constant_folding: bool = True
) -> IRGraph:
    """Convert torch.nn.Module based model into IRGraph

    Args:
        model (torch.nn.Module): single-device model description
        dummy_input (Dict[str, Any]):
            dummy input of model, the keys are the names of forward arguments.
        constant_folding (bool):
            whether to use constant folding. Default True.
        attr_save_dir (Union[str, Path]): directory to save content (attribtes)

    Returns:
        IRGraph: IRGraph of model
    """
    traced_model = to_fx_graph(model, dummy_input)
    _logger.debug(f'the traced model is:\n{traced_model}')
    graph = to_ir_graph(traced_model, dummy_input, attr_savedir, constant_folding)
    return graph
