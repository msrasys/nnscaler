#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from .version import __version__
from .parallel import (
    ParallelModule,
    ComputeConfig,
    ReuseType,
    BroadcastGenFilesStrategy,
    parallelize,
    build_optimizer,
    merge_state_dicts,
    load_merged_state_dict,
    load_from_rank_state_dicts,
    deduped_state_dict,
    load_deduped_state_dict,
    broadcast_weights,
    load_sharded_state_dict,
    align_state_dict_names,
    sync_grad_when,
    trimmed_broadcast_merged_state_dict,
    load_merged_state_dict_from_rank,
)
from nnscaler.graph.parser.register import register_op
from nnscaler.graph.schedule.module_streams import ModuleStreamRule
from nnscaler.runtime.weight_accumulator import WeightGradientAccumulator, prepare_weight_backward
from nnscaler.runtime.stream import ModuleStreams
from nnscaler.runtime.async_op import AsyncTransport, MODULE_STREAM_PROTOCOL_VERSION
from nnscaler.runtime.checkpoint_tail import checkpoint_save_for_backward, register_checkpoint_tail
from nnscaler.runtime.function.function import (
    anchor,
    constant_folding,
    no_constant_folding,
    fold_constant,
)
from nnscaler.runtime.f16_optimizer import MixedPrecisionAdam, MixedPrecisionAdamW
from nnscaler.runtime.hybrid_optimizer import HybridLRScheduler, HybridOptimizer
from nnscaler.utils import (
    mark_dynamic,
    get_dynamic,
)


def __getattr__(name):
    # Protocol-v1 adapters imported the raw registrar and result type. Older
    # generated modules also evaluated BackwardValue in Python annotations.
    if name in ('AsyncResult', 'register_async_op'):
        from nnscaler.runtime import async_op
        return getattr(async_op, name)
    if name == 'BackwardValue':
        from nnscaler.runtime.backward import BackwardValue
        return BackwardValue
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def init():
    """
    Initialize the nnscaler library.

    It will initialize torch distributed nccl process_group
    and set the default cuda device according to the local rank of the process.

    It is recommended to call this function before any other nnscaler functions,
    although it is optional if you initialize the torch distributed nccl process_group
    and set the default cuda device by yourself.

    Please note that you should intialize torch distributed process_group with a large timeout (6 hours, for example),
    because the parallelization of modules may take a long time,
    and the default timeout (30 minutes) may be too short.

    Returns:
        None
    """
    from nnscaler import runtime
    runtime.device.init_device()
    _ = runtime.resource.EnvResource()


def uninit():
    """
    Uninitialize the nnscaler library.

    It releases NNScaler's subgroups in a consistent order, then destroys the
    default process group if NNScaler initialized it. Call this before destroying
    an externally initialized default group.

    Returns:
        None
    """
    from nnscaler.runtime.device import uninit_device
    uninit_device()


def _check_torch_version():
    import torch
    import logging
    torch_version = str(torch.__version__).split('+')[0]
    torch_version = tuple(int(v) for v in torch_version.split('.')[:2])
    if torch_version < (2, 0):
        logging.warning(f"expected PyTorch version >= 2.0 but got {torch_version}")


_check_torch_version()
