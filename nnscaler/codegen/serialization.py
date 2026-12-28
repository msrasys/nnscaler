#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Fast worker transport for code generation, with conservative callable handling."""

import importlib
import pickle
import sys
import types
from typing import Any, BinaryIO, Optional

import dill


def _importable_module(obj: Any) -> Optional[str]:
    """Return the module when ordinary pickle can import this exact object."""
    module_name = getattr(obj, '__module__', None)
    qualname = getattr(obj, '__qualname__', '')
    module = sys.modules.get(module_name)
    if (module_name in (None, '__main__', '__mp_main__')
            or module is None or getattr(module, '__spec__', None) is None
            or not qualname or '<locals>' in qualname):
        return None
    value = module
    try:
        for part in qualname.split('.'):
            value = getattr(value, part)
    except AttributeError:
        return None
    if value is obj or (isinstance(obj, types.MethodType) and value == obj):
        return module_name
    return None


def _registered_op_module(runtime_fn: Any) -> Optional[str]:
    # Function.apply is inherited from torch.autograd.Function: import the
    # registered subclass's module, not torch.autograd.function.
    # Depending on the PyTorch version and trace history, apply may be
    # a Python class method or a bound built-in method of the same subclass.
    if isinstance(runtime_fn, (types.MethodType, types.BuiltinMethodType)) and isinstance(runtime_fn.__self__, type):
        return _importable_module(runtime_fn.__self__)
    return _importable_module(runtime_fn)


def _load_registered_factory(module_name: str, signature: str, fallback: bytes):
    from nnscaler.graph.parser.register import CustomizedOps

    importlib.import_module(module_name)
    # A module may expose its runtime function globally but register the op
    # only from a setup function in the parent process.
    if signature in CustomizedOps.kOpMap:
        return CustomizedOps.kOpMap[signature]
    return dill.loads(fallback)


def _load_dill_callable(data: bytes):
    return dill.loads(data)


def _can_copy_callable_state(value: Any) -> bool:
    """Whether a separate dill memo cannot split mutable captured state."""
    if type(value) in (type(None), bool, int, float, complex, str, bytes):
        return True
    if type(value) in (tuple, frozenset):
        return all(_can_copy_callable_state(item) for item in value)
    if isinstance(value, types.ModuleType):
        return value.__name__ not in ('__main__', '__mp_main__') and sys.modules.get(value.__name__) is value
    if isinstance(value, (types.FunctionType, type)):
        return _importable_module(value) is not None
    return False


def _is_reshape_modifier(function) -> bool:
    return (
        function.__module__ == 'nnscaler.graph.function.function'
        and function.__qualname__ == '_reshape_anno.<locals>.modifier'
    )


def _can_copy_closure_cell(function, name: str, value: Any) -> bool:
    if _can_copy_callable_state(value):
        return True
    # Reshape partition rules capture the output shape (`ou_shape`), or in
    # existing graph caches the dimension lookup tables (`ifirst`, `ofirst`).
    # These are lists, but the modifier only reads them, so a copy is equivalent.
    return (
        _is_reshape_modifier(function)
        and name in ('ou_shape', 'ifirst', 'ofirst')
        and type(value) is list
        and all(item is None or type(item) in (int, str) for item in value)
    )


class CodegenPickler(pickle.Pickler):
    """Use C pickle for the graph and dill only for non-importable functions."""

    def __init__(self, stream: BinaryIO, *, module_codegen):
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        from nnscaler.graph.parser.register import CustomizedOps

        references = {}
        self._factories = {}
        self._factory_fallbacks = {}
        self._registered_factories = {}
        self._closure_owners = {}
        for signature, factory in CustomizedOps.kOpMap.items():
            module_name = _registered_op_module(CustomizedOps.kOpRuntime.get(signature))
            if module_name is not None:
                references[signature] = (module_name, signature)
                self._factories[id(factory)] = references[signature]
                self._registered_factories[signature] = factory

        # graph.ckp recreates local factory functions through dill. Their
        # identities differ from kOpMap even though their signatures match.
        graph = getattr(getattr(module_codegen, 'execplan', None), 'graph', None)
        if graph is not None:
            for node in graph.nodes(flatten=True):
                factory = getattr(node, '_create_fn', ())
                reference = references.get(getattr(node, 'signature', None))
                if factory and reference is not None:
                    self._factories[id(factory[0])] = reference

    def reducer_override(self, obj):
        if isinstance(obj, type) and obj.__module__ in ('__main__', '__mp_main__'):
            raise pickle.PicklingError('codegen class belongs to the entry point')
        if isinstance(obj, types.MethodType) and getattr(obj.__self__, obj.__func__.__name__, None) != obj:
            # pickle restores a bound method by attribute lookup on its instance,
            # which would turn `super().emit` into the subclass override.
            raise pickle.PicklingError('codegen method is not what attribute lookup returns')
        if isinstance(obj, types.FunctionType):
            reference = self._factories.get(id(obj))
            if reference is not None:
                signature = reference[1]
                if signature not in self._factory_fallbacks:
                    self._factory_fallbacks[signature] = dill.dumps(
                        self._registered_factories[signature], protocol=pickle.HIGHEST_PROTOCOL)
                return _load_registered_factory, (*reference, self._factory_fallbacks[signature])
            if _importable_module(obj) is None:
                # Separately dumping functions that share closure cells would
                # split their state. Preserve the legacy whole-payload memo
                # in that case instead.
                for name, cell in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
                    owner = self._closure_owners.setdefault(id(cell), obj)
                    # The modifiers of one reshape share cells that none of them rebinds,
                    # so each can carry its own copy.
                    if owner is not obj and not (_is_reshape_modifier(obj) and _is_reshape_modifier(owner)):
                        raise pickle.PicklingError('codegen callables share closure state')
                    try:
                        value = cell.cell_contents
                    except ValueError:  # An empty closure cell has no state to share.
                        continue
                    if not _can_copy_closure_cell(obj, name, value):
                        raise pickle.PicklingError(
                            f'codegen callable {obj.__qualname__} captures {type(value).__name__} state')
                state = (*(obj.__defaults__ or ()), *(obj.__kwdefaults__ or {}).values(), *obj.__dict__.values())
                if not all(_can_copy_callable_state(value) for value in state):
                    raise pickle.PicklingError('codegen callable has mutable defaults or attributes')
                return _load_dill_callable, (dill.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL),)
        return NotImplemented
