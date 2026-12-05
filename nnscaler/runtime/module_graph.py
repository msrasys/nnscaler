# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Compatibility for packages that imported module graph staging unconditionally."""


def _retired(*args, **kwargs):
    raise RuntimeError("Module CUDA graph staging was retired. Remove cuda_graph from the module "
                       "stream rule and regenerate the package.")


prepare_module_graph = run_module_graph = prepare_module_graphs = _retired
register_capture_context = module_graph_stats = ModuleGraph = _retired
