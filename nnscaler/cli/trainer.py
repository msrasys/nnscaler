#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import sys, os
import copy
import warnings
import shutil
import logging
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import psutil
import xxhash

from tqdm import tqdm

import nnscaler
from nnscaler.parallel import ParamInitStrategy, align_state_dict_names
from nnscaler.runtime.checkpoint import _rank_state_dict_parts
from nnscaler.runtime.device import DeviceGroup
from nnscaler.utils import broadcast_mixed_data, is_running_distributed, StepwiseConfig
from nnscaler.runtime.module import ParallelModule

from .trainer_args import AggregatedOutputs, TrainerArgs, fix_input
from .train_hook import AggregatedTrainHook, TrainHook, TrainHookHost
from .mixed_module import parallelize_model, mixin_module
from .serialization import Checkpointer


logger = logging.getLogger(__name__)

_DIGEST_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB looks good enough


def _rank_file_step(state_dict: Optional[Dict[str, Any]]) -> int:
    """Encode a missing step as -1 and invalid metadata as -2 for collective validation."""
    status = state_dict.get('train_status', {}) if state_dict is not None else {}
    step = -1
    if not isinstance(status, dict):
        step = -2
    elif 'finished_train_steps' in status:
        step = status['finished_train_steps']
        if type(step) is not int or not 0 <= step <= torch.iinfo(torch.int64).max:
            step = -2
    return step


def _rank_files_need_reshard(
    state_dict: Optional[Dict[str, Any]], directory: Path, *, layout_changed: bool = False,
) -> bool:
    """Agree on the load path and validate the update in a single collective."""
    # MAX gives migration priority over missing local metadata. Direct loads
    # require either a step on every rank or legacy metadata on every rank.
    direct, missing_step, reshard = range(3)
    step = _rank_file_step(state_dict)
    route = missing_step if step == -1 else direct
    if layout_changed or state_dict is None:
        route = reshard
    # Ignore missing steps in the extrema so one absent rank cannot hide
    # disagreement between two known updates. A malformed step (-2) still
    # makes the third value positive and is reported by every rank.
    neg_step = torch.iinfo(torch.int64).min if step == -1 else -step
    device = 'cuda' if dist.get_backend() == dist.Backend.NCCL else 'cpu'
    decision = torch.tensor([route, step, neg_step], dtype=torch.int64, device=device)
    dist.all_reduce(decision, op=dist.ReduceOp.MAX)
    route, highest, neg_lowest = decision.tolist()
    if neg_lowest > 0:
        raise ValueError(f'Invalid training step in rank checkpoints in {directory}')
    # Check before the leader starts merging and its peers enter a broadcast.
    if highest >= 0 and (route == missing_step or highest != -neg_lowest):
        raise ValueError(f'Inconsistent training steps in rank checkpoints in {directory}')
    return route == reshard


def _initialization_digest(
    tensor: torch.Tensor, buffers: List[torch.Tensor],
) -> str:
    digest = xxhash.xxh3_128()
    digest.update(repr((str(tensor.dtype), tuple(tensor.shape))).encode())
    if (
        tensor.device.type != 'cuda' or tensor.layout != torch.strided
        or not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg()
    ):
        # Fallback to synchronous CPU copy if the tensor is not suitable for async copy.
        value = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(value.numpy())
        return digest.hexdigest()

    value = tensor.detach().reshape(-1).view(torch.uint8)
    if not value.numel():
        return digest.hexdigest()

    if not buffers:
        buffers.extend(
            torch.empty(_DIGEST_CHUNK_SIZE, dtype=torch.uint8, device='cpu', pin_memory=True)
            for _ in range(2)
        )
    stream = torch.cuda.current_stream(tensor.device)
    try:
        previous = None
        for index, offset in enumerate(range(0, value.numel(), _DIGEST_CHUNK_SIZE)):
            chunk = value[offset:offset + _DIGEST_CHUNK_SIZE]
            current = buffers[index % 2][:chunk.numel()]
            current.copy_(chunk, non_blocking=True)
            # The previous copy is complete; hash it while the current copy runs.
            if previous is not None:
                digest.update(previous.numpy())
            stream.synchronize()
            previous = current
        if previous is not None:
            digest.update(previous.numpy())
    finally:
        # Keep source storage alive and finish pending copies even if hashing fails.
        stream.synchronize()
    return digest.hexdigest()


def check_param_init(model: torch.nn.Module, *, npb_only: bool = False) -> None:
    """Check initial replicas, or only SHARD non-persistent buffers on resume."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return

    hashes: Dict[Tuple[Any, ...], str] = {}
    buffers: List[torch.Tensor] = [] # will be allocated lazily as needed
    error = None
    try:
        for prefix, module in model.named_modules():
            if isinstance(module, ParallelModule):
                strategy = module.compute_config.param_init_strategy
                if strategy == ParamInitStrategy.FILE or (
                    npb_only and strategy != ParamInitStrategy.SHARD
                ):
                    continue
                for attr, meta in module.fullmap.items():
                    if npb_only and attr not in module._non_persistent_buffers_set:
                        continue
                    tensor = getattr(module, attr)
                    zero_meta = module.get_zero3_attr_meta(attr)
                    zero_range = None
                    if zero_meta is not None:
                        if zero_meta.start >= zero_meta.end:
                            continue
                        zero_range = (zero_meta.start, zero_meta.end)
                        # Compare retained values only, excluding ZeRO-3 padding.
                        # (BTW, tensor doesn't contain padding in zero1 case)
                        tensor = tensor.reshape(-1)[:zero_meta.end - zero_meta.start]
                    slicers = (slice(None),) * len(meta.shape) if meta.slicers is Ellipsis else meta.slicers
                    # Only the same TP/PP shard and ZeRO-3 interval are replicas.
                    key = (
                        'parallel', prefix, meta.orig_name, tuple(meta.shape),
                        tuple(s.indices(size) for s, size in zip(slicers, meta.shape)),
                        meta.val_chunks, zero_range,
                    )
                    hashes[key] = _initialization_digest(tensor, buffers)
            else:
                for name, tensor in (
                    list(module.named_parameters(recurse=False))
                    + list(module.named_buffers(recurse=False))
                ):
                    if npb_only and name not in module._non_persistent_buffers_set:
                        continue
                    hashes[('module', prefix, name)] = _initialization_digest(tensor, buffers)
    except Exception as exc:
        # Every rank must reach the same collective even if local hashing fails.
        error = exc

    payload = (hashes, None if error is None else f'{type(error).__name__}: {error}')
    gathered: List[Optional[Tuple[Dict[Tuple[Any, ...], str], Optional[str]]]] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)

    failures = []
    mismatches = []
    references = {}
    for rank, (rank_hashes, failure) in enumerate(gathered):
        if failure is not None:
            failures.append(f'rank {rank}: {failure}')
        for key, digest in rank_hashes.items():
            owner, reference = references.setdefault(key, (rank, digest))
            if digest != reference:
                mismatches.append(f'{key!r} (ranks {owner}, {rank})')

    if failures:
        raise RuntimeError("Parameter initialization failed: " + "; ".join(failures)) from error

    if mismatches:
        raise RuntimeError("Parameter initialization differs across ranks: " + "; ".join(mismatches))


@dataclass
class TrainStatus:
    best_loss = float('inf')
    # the train steps done (forward/backward/optimizer step) so far
    # This will be updated after optimizer.step is done, but before validation/logging metrics/saving checkpoint.
    finished_train_steps: int = 0


@dataclass
class _StepStat:
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    lr: Optional[float] = None
    gnorm: Optional[float] = None


class Trainer:
    def __init__(self,
        argv: Optional[List[str]] = None,
        *,
        train_args: Optional[Union[Dict[str, Any], TrainerArgs]] = None
    ):
        """
        Args:
            argv (Optional[List[str]]): command line arguments. If not specified, sys.argv[1:] will be used
            train_args: a dict used to construct TrainerArgs or TrainerArgs object itself.
        """
        if train_args is not None:
            if argv is not None:
                raise ValueError("argv and train_args can not be specified together")
            if isinstance(train_args, TrainerArgs):
                self.train_args = train_args
            else:
                if not isinstance(train_args, dict):
                    raise ValueError(f"train_args should be a dict or TrainerArgs, got {type(train_args)}")
                self.train_args = TrainerArgs.from_dict(train_args)
        else:
            cli_args = argv or sys.argv[1:]  # remove the leading script name from sys.argv
            self.train_args = TrainerArgs.from_cli(cli_args)

        self.rank = None
        self.world_size = None
        self.local_world_size = None
        self.local_rank = None
        self.node_rank = None
        self.sync_group = None
        self.model = None
        self.optimizer = None
        self.dataset = {'train': None, 'val': None, 'test': None}
        self.dataloader: Dict[str, Optional[DataLoader]] = {'train': None, 'val': None, 'test': None}
        self.dataloader_resumed = False  # whether the dataloader is resumed from checkpoint
        self.lr_scheduler = None
        self.train_status = TrainStatus()
        self.dummy_input = None
        self.total_train_steps_per_epoch: Dict[int, int] = {}
        self.max_train_steps = None
        self.loggers = []
        self.hook = None
        self.checkpointer = None
        # RNG states pending resume; reset to None after resuming
        self.rng_states_from_resume: dict[str, torch.Tensor] | None = None
        self.profiler = None

    def run(self):
        try:
            self._setup()
            if not self.train_args.compile_mode:
                self._train()
        finally:
            if self.checkpointer:
                self.checkpointer.flush()
            for stage in ['train', 'val', 'test']:
                if self.dataloader[stage] is not None and (close_fn := getattr(self.dataloader[stage], 'close', None)):
                    close_fn()
                self.dataset[stage] = None
                self.dataloader[stage] = None
            if self.hook:
                self.hook.on_finalize(self)
            self._log_finalize()
            # It is very common to use `torch.distributed` after training
            # So let's not uninitialize nnscaler here.
            # TODO: make it configurable?
            # nnscaler.uninit()

    def _fix_input(self, input):
        return fix_input(input, self.train_args.input_dtype)

    def _setup(self):
        if is_running_distributed():
            nnscaler.init()
            if DeviceGroup().local_rank == 0:
                logging.getLogger().setLevel(logging.INFO)
            else:
                logging.getLogger().setLevel(logging.WARNING)

        self.train_args.init_env(self)
        self.checkpointer = self.train_args.create_checkpointer()

        # make sure all ranks are synchronized after init_env
        if is_running_distributed():
            torch.distributed.barrier()

        compile_only = self.train_args.compile_mode

        # load a dummy input from training dataset
        self.dummy_input = self.train_args.dummy_input

        # When resuming from checkpoint, skip loading the full init weights
        # (fullmodel.pt) since they will be overridden by the checkpoint.
        # Non-persistent buffers are restored using the configured initialization strategy.
        is_resuming = self.train_args.checkpoint.get_resume_checkpoint() is not None
        init_params = not is_resuming

        check_init = self.train_args.debug.param_init_check and not compile_only
        pmodel = parallelize_model(
            self.train_args, self.dummy_input,
            load_module=not compile_only,
            build_buckets=not self.train_args.should_delay_bucket_building(),
            checkpointer=self.checkpointer,
            init_params=init_params,
        )
        if compile_only:
            return

        torch.distributed.barrier()

        # create dataset and dataloader
        for stage in ['train', 'val', 'test']:
            self.dataset[stage] = self.train_args.create_dataset(stage)

        for stage in ['train', 'val', 'test']:
            self.dataloader[stage] = self.train_args.create_dataloader(stage, self.dataset[stage])
            if self.dataloader[stage] is not None \
                and not self.dataloader[stage].drop_last \
                and len(self.dataset[stage]) % (self.train_args.micro_batch_size * self.train_args.scaling_factor) != 0:
                    warnings.warn(
                        f"Length of {stage} dataset ({len(self.dataset[stage])}) "
                        f"is not multiple of micro_batch_size * scale_factor ({self.train_args.micro_batch_size * self.train_args.scaling_factor}). "
                        f"In this case, the train_step for the last batch of samples can fail! "
                        f"You can specify `drop_last=True` in DataLoader to fix this problem."
                    )

        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()
        self.local_world_size = int(os.environ.get('LOCAL_WORLD_SIZE'))
        self.local_rank = int(os.environ.get('LOCAL_RANK'))
        self.node_rank = int(os.environ.get('GROUP_RANK'))
        assert self.rank // self.local_world_size == self.node_rank
        self.local_ranks = list(
            range(
                self.node_rank * self.local_world_size,
                (self.node_rank + 1) * self.local_world_size
            )
        )
        self.local_rank0 = self.local_ranks[0]
        # create local process groups
        DeviceGroup().get_groups([
            list(range(local_rank0, local_rank0 + self.local_world_size))
            for local_rank0 in range(0, self.world_size, self.local_world_size)
        ])
        # the local rank 0 of every node, used to broadcast checkpoint across nodes
        # when `slow_fs` is enabled (see `_load_checkpoint`)
        self.node_leader_ranks = list(range(0, self.world_size, self.local_world_size))
        DeviceGroup().get_group(self.node_leader_ranks)

        self.total_train_steps_per_epoch = self._get_train_steps_per_epoch()

        if self.train_args.max_epochs and self.train_args.max_train_steps:
            self.max_train_steps = min(
                self._get_steps_of_epochs(self.train_args.max_epochs),
                self.train_args.max_train_steps
            )
        elif self.train_args.max_train_steps:
            self.max_train_steps = self.train_args.max_train_steps
        else:
            assert self.train_args.max_epochs, "max_epochs or max_train_steps should be specified"
            self.max_train_steps = self._get_steps_of_epochs(self.train_args.max_epochs)

        _, self.sync_group = self.train_args.compute_config.get_sync_group()
        self.model = pmodel
        if isinstance(self.model, ParallelModule) and self.model.use_scheduler:
            compiled_nmicros = self.model.nmicros_per_scheduler_step
            compiled_nmicros = {compiled_nmicros} if isinstance(compiled_nmicros, int) else set(compiled_nmicros)
            update_freq = self.train_args.update_freq
            update_freq_values = {update_freq} if isinstance(update_freq, int) else set(update_freq.values())
            # the runtime update_freq value(s) must be schedulers the model was compiled with
            if not update_freq_values <= compiled_nmicros:
                raise ValueError(
                    f"update_freq value(s) {sorted(update_freq_values)} must be a subset of the "
                    f"compiled nmicros_per_scheduler_step {sorted(compiled_nmicros)}"
                )
        self.model.cuda()
        self.optimizer = self.train_args.create_parallel_optimizer(self.model)
        if check_init:
            assert self.model is not None
            logger.info("Checking parameter consistency across all ranks.")
            check_param_init(self.model, npb_only=not init_params)
            logger.info("Parameter consistency check completed.")

        # unify the interface of ParallelModule and partial-parallelized model
        self.model = mixin_module(self.model, self.optimizer)
        # Here we carefully scale down the gradient locally with 1/scale_factor before reduce,
        # (the reduce op is `sum` by default, follow torch's c10d, grad is divided by scaling_factor before allreduce)
        # and scale up the gradient after reduce
        # (see `train_args.optimizer.grad_reduction`` handling in `train_epoch`).
        # This is useful to avoid overflow when the gradients are large.
        def reducer_pre_hook(reducer, grad):
            grad.div_(self.train_args.optimizer.grad_reduce_divisor or self.train_args.scaling_factor)
        self.optimizer.register_reducer_pre_hook(reducer_pre_hook)
        # Currently we never pass `last_epoch` to its constructor
        self.lr_scheduler = self.train_args.create_lr_scheduler(self.optimizer)
        self.loggers = self.train_args.create_loggers()
        self.profiler = self.train_args.create_profiler()

        supported_hook_components = [
            self.model,
            self.optimizer,
            self.lr_scheduler,
            self.checkpointer,
        ]
        component_hooks = []
        for component in supported_hook_components:
            if isinstance(component, TrainHook):
                component_hooks.append(component)
            if isinstance(component, TrainHookHost):
                component_hooks.extend(component.get_hooks())

        # dedup hooks
        component_hooks = list({id(hook): hook for hook in component_hooks}.values())

        self.hook = AggregatedTrainHook(
            component_hooks
            + [self.train_args.create_hook()]
        )

        self._log_config(self.train_args.to_dict())
        self._load_checkpoint()

        self.hook.after_setup(self)

    @classmethod
    def _merge_checkpoint(cls, checkpoint_files: List[str],
        *,
        model_only: bool = False,
        checkpointer: Optional[Checkpointer] = None,
        collect_only: bool = False,
        preloaded: Optional[Dict[Path, Dict[str, Any]]] = None,
    ):
        """
        Combine the per-rank checkpoint files into one state dict.

        With `collect_only=True` the model and optimizer state dicts are kept as per-rank
        lists for `nnscaler.load_from_rank_state_dicts` (`save_type` 'reshard'); only the
        non-tensor entries are combined. `preloaded` can supply the original per-rank
        state already read while deciding whether the layout can be loaded directly.
        """
        checkpointer = checkpointer or Checkpointer()
        state_dicts = []
        for f in checkpoint_files:
            if preloaded and f in preloaded:
                state_dict = preloaded[f].copy() if model_only else preloaded[f]
            else:
                state_dict = checkpointer.load(f)
            if model_only:
                # we pop optimizer state to save cpu memory
                state_dict.pop('optimizer', None)
            if _rank_file_step(state_dict) == -2:
                raise ValueError(f'Invalid training step in rank checkpoint {f}')
            state_dicts.append(state_dict)
        for i in range(1, len(state_dicts)):
            # NOTE: train_args can be different in different ranks
            # for example, profiling related args can be different,
            # so we don't want to enforce them to be the same across ranks.
            if _rank_file_step(state_dicts[i]) != _rank_file_step(state_dicts[0]):
                raise ValueError(f'Inconsistent training steps in {checkpoint_files[0]} and {checkpoint_files[i]}')
            if state_dicts[i]['train_args']['model'] != state_dicts[0]['train_args']['model']:
                raise ValueError(f"model config in {checkpoint_files[i]} is different from {checkpoint_files[0]}")
            if state_dicts[i].get('lr_scheduler', None) != state_dicts[0].get('lr_scheduler', None):
                raise ValueError(f"lr_scheduler state in {checkpoint_files[i]} is different from {checkpoint_files[0]}")

        if collect_only:
            module_state_dict = [s['model'] for s in state_dicts]
            opt_state_dict = [s['optimizer'] for s in state_dicts] if not model_only else None
        else:
            module_state_dict, opt_state_dict = nnscaler.merge_state_dicts(
                [s['model'] for s in state_dicts],
                [s['optimizer'] for s in state_dicts] if not model_only else None,
            )
        if model_only:
            return {'model': module_state_dict}
        train_args = copy.deepcopy(state_dicts[0]['train_args'])
        train_args['checkpoint']['save_type'] = 'reshard' if collect_only else 'merged'

        global_keys = {
            'model', 'optimizer', 'train_args',
            'train_status', 'lr_scheduler', 'rank', 'nnscaler'
        }
        # for extra keys (including `dataloader` and `rng_states`), we will not merge them.
        # Intead we will collect them from all state_dicts
        extra_keys: Dict[str, list] = {}
        for s in state_dicts:
            extra_keys.update({k: [] for k in s.keys() if k not in global_keys})
        if extra_keys:
            sorted_state_dicts = sorted(state_dicts, key=lambda x: x['rank'])
            for s in sorted_state_dicts:
                for k in extra_keys:
                    extra_keys[k].append(s.get(k, None))

        merged_state_dict = {
            'model': module_state_dict,
            'optimizer': opt_state_dict,
            'lr_scheduler': state_dicts[0].get('lr_scheduler', None),
            'train_status': state_dicts[0]['train_status'],
            'train_args': train_args,
            'nnscaler': state_dicts[0]['nnscaler'],
            **extra_keys,
        }
        return merged_state_dict

    def _align_rank_file(
        self, module_state_dict: Dict[str, Any], optimizer_state_dict: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        Return this rank's model state dict with names aligned to the current model when it can
        be loaded directly, else None. Loadable means the checkpoint holds exactly the model's
        ParallelModules and `align_state_dict_names` accepts the model and optimizer state dicts
        (generated names and tensor IDs may differ). The aligned dict makes the alignment inside
        `load_sharded_state_dict` / `load_deduped_state_dict` an identity mapping.
        """
        suffix = ParallelModule.EXTRA_STATE_KEY
        saved = {key[:-len(suffix)] for key in module_state_dict if key.endswith(suffix)}
        current = {
            f'{prefix}.' if prefix else ''
            for prefix, m in self.model.named_modules(remove_duplicate=False) if isinstance(m, ParallelModule)
        }
        if saved != current:
            logger.warning(f"Parallel modules in the checkpoint {sorted(saved)} differ from the model's {sorted(current)}.")
            return None
        try:
            return align_state_dict_names(self.model, module_state_dict, self.optimizer, optimizer_state_dict)
        except ValueError as e:
            logger.warning(f"This rank's checkpoint file cannot be loaded directly: {e}")
            return None

    def _broadcast_merged_state_dict(
        self,
        state_dict: Dict[str, Any],
        src_rank: int = 0,
        dst_ranks: Optional[list[int]] = None,
    ):
        """
        Broadcast the merged state dict to all ranks.
        """
        dst_ranks = dst_ranks or list(range(torch.distributed.get_world_size()))
        if src_rank not in dst_ranks or self.rank not in dst_ranks:
            raise ValueError(f"src_rank and current rank must be in dst_ranks: {dst_ranks}")
        pg = DeviceGroup().get_group(dst_ranks)

        if self.rank == src_rank:
            if state_dict is None:
                raise ValueError("state_dict should not be None in rank 0 when broadcasting")
        else:
            if state_dict is not None:
                raise ValueError("state_dict should be None in other ranks when broadcasting")

        return broadcast_mixed_data(state_dict, src_rank=src_rank, group=pg, device='cpu')

    @classmethod
    def merge_checkpoint(cls, checkpoint_files: List[str], output_file: str,
        *,
        model_only: bool = False,
        checkpointer: Optional[Checkpointer] = None,
        serializer: Optional[str] = None,
        serializer_args: Optional[dict[str, Any]] = None,
    ):
        if checkpointer is not None:
            if serializer is not None or serializer_args is not None:
                raise ValueError("serializer and serializer_args should not be specified when checkpointer is given")
        else:
            checkpointer = Checkpointer(serializer=serializer, serializer_args=serializer_args)

        merged_state_dict = cls._merge_checkpoint(
            checkpoint_files,
            model_only=model_only,
            checkpointer=checkpointer,
        )
        checkpointer.save(merged_state_dict, output_file)
        checkpointer.flush()

    def _log_finalize(self):
        for logger in self.loggers:
            logger.finalize()

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None, *, tag: Optional[str] = None):
        step = step or self.train_status.finished_train_steps
        for logger in self.loggers:
            logger.log_metrics(metrics, step, tag=tag)

    def _log_config(self, config: Dict):
        for logger in self.loggers:
            logger.setup(config)

    def _load_checkpoint(self):
        resume_from = self.train_args.checkpoint.get_resume_checkpoint()
        if not resume_from:
            return
        logger.info(f"Resuming from {resume_from}")
        trimmed_broadcast_required = False
        load_from_merged = False

        slow_fs = self.train_args.checkpoint.resume_from.slow_fs
        save_memory = self.train_args.checkpoint.resume_from.save_memory

        def _broadcast_to_node_leaders(state_dict):
            # broadcast only to each node's leader
            if self.local_rank == 0:
                logger.info("Broadcasting merged checkpoint to node leaders.")
                state_dict = self._broadcast_merged_state_dict(
                    state_dict, src_rank=0, dst_ranks=self.node_leader_ranks
                )
                logger.info("Broadcasted merged checkpoint to node leaders.")
                return state_dict
            return None

        def _broadcast_to_local_ranks(state_dict):
            logger.info(f"Broadcasting merged checkpoint to in-node ranks.")
            state_dict = self._broadcast_merged_state_dict(
                state_dict, src_rank=self.local_rank0, dst_ranks=self.local_ranks
            )
            logger.info(f"Broadcasted merged checkpoint to in-node ranks.")
            return state_dict

        def _broadcast_to_all_ranks(state_dict):
            logger.info("Broadcasting merged checkpoint to all ranks.")
            state_dict = self._broadcast_merged_state_dict(
                state_dict, src_rank=0, dst_ranks=None
            )
            logger.info("Broadcasted merged checkpoint to all ranks.")
            return state_dict

        def _broadcast_before_trimmed_broadcast(state_dict, innode_broadcast):
            """Distribute the merged state dict before the trimmed broadcast.

            see `ResumeOptions` for the behavior of `slow_fs` and `save_memory`.

            `innode_broadcast` tells whether an in-node broadcast is needed when
            neither `slow_fs` nor `save_memory` is set:
            - file: every rank has already read the full dict, so no
              broadcast is needed (`innode_broadcast=False`).
            - sharded: only each node's local rank 0 merged the dict, so it
              must be broadcast to the other ranks in the node (`innode_broadcast=True`).
            """
            if slow_fs:
                # only rank 0 has state dict
                if save_memory:
                    # broadcast only to each node's leader; the trimmed broadcast
                    # below will distribute it to the other ranks in trimmed broadcast
                    state_dict = _broadcast_to_node_leaders(state_dict)
                else:
                    # broadcast the full merged state dict from global rank 0 to all ranks in one step
                    state_dict = _broadcast_to_all_ranks(state_dict)
            else:
                # all local rank 0 have state dict
                if save_memory:
                    # no need to broadcast
                    # below will distribute it to the other ranks in trimmed broadcast
                    pass
                elif innode_broadcast:
                    # if `innode_broadcast` is False, it means that every rank has already read the full dict
                    # (e.g., when `resume_from` is a merged checkpoint file) so no broadcast is needed
                    # If `innode_broadcast` is True, it means that only each node's local rank 0 has the full dict
                    # (e.g., when `resume_from` is a sharded checkpoint directory)
                    # so we need to broadcast it to the other ranks in the node.
                    state_dict = _broadcast_to_local_ranks(state_dict)
            return state_dict

        if resume_from.is_file():
            # when we load from merged checkpoint
            load_from_merged = True
            trimmed_broadcast_required = save_memory
            if slow_fs:
                # slow filesystem: only the global rank 0 reads the file,
                should_read = self.rank == 0
            elif save_memory:
                # each node's local rank 0 reads the file
                should_read = self.local_rank == 0
            else:
                # every rank reads and uses the full merged state dict
                should_read = True

            if should_read:
                state_dict = self.checkpointer.load(resume_from)
                if convert_fn := self.train_args.checkpoint.resolved_convert_fn:
                    state_dict = convert_fn(state_dict)
            else:
                state_dict = None

            state_dict = _broadcast_before_trimmed_broadcast(state_dict, False)
        else:
            ckpt_files = self.checkpointer.list_checkpoints(resume_from)
            rank_ckpt_files = {int(f.stem): f for f in ckpt_files if f.stem.isdigit()}
            if not rank_ckpt_files or set(rank_ckpt_files) != set(range(len(rank_ckpt_files))):
                raise ValueError(f"Checkpoint files in {resume_from} are not complete: {rank_ckpt_files.keys()}")
            with_merged = self.train_args.checkpoint.resume_from.with_merged

            def load_merged_rank_files(preloaded=None):
                # merge the checkpoint files from all ranks and broadcast to all ranks
                torch.distributed.barrier()
                # normally each node's local rank 0 reads and merges the checkpoint files.
                # with a slow filesystem, only the global rank 0 reads and merges them,
                # then broadcasts the merged state dict to the local rank 0 of every node.
                if self.rank == 0 or (not slow_fs and self.local_rank == 0):
                    logger.info(f"Merging checkpoint files from {resume_from}")
                    state_dict = self._merge_checkpoint(
                        list(rank_ckpt_files.values()), checkpointer=self.checkpointer, preloaded=preloaded)
                else:
                    state_dict = None

                # Release the source shard before receiving the merged model.
                if preloaded:
                    preloaded.clear()
                return _broadcast_before_trimmed_broadcast(state_dict, True)

            if with_merged:
                load_from_merged = True
                trimmed_broadcast_required = save_memory
                state_dict = load_merged_rank_files()
            else:
                # each rank loads its own file; fall back to assembling its shard from all files
                # when the files no longer match this run's layout
                local_state = aligned = None
                if len(rank_ckpt_files) != self.world_size:
                    logger.warning(f"World size changed from {len(rank_ckpt_files)} to {self.world_size}.")
                else:
                    # `_align_rank_file` checks everything that makes the file loadable (parallel
                    # layout, ZeRO buckets, parameter order); other compute_config changes are fine.
                    # Keep the unmodified source layout until every rank agrees. Even
                    # if this rank aligns, a peer can still require reassembly.
                    local_state = self.checkpointer.load_for_rank(resume_from, self.rank)
                    aligned = self._align_rank_file(local_state['model'], local_state.get('optimizer'))
                # A layout change may affect only some ranks (e.g. one pipeline stage), but the
                # sharded loaders synchronize all ranks, so every rank must take the same path.
                reshard = aligned is None
                if self.world_size > 1:
                    reshard = _rank_files_need_reshard(local_state, resume_from, layout_changed=reshard)
                elif _rank_file_step(local_state) == -2:
                    raise ValueError(f'Invalid training step in rank checkpoint in {resume_from}')
                if not reshard:
                    state_dict = local_state
                    state_dict['model'] = aligned
                else:
                    load_from_merged = True
                    preloaded = {rank_ckpt_files[self.rank]: local_state} if local_state is not None else None
                    local_state = aligned = None
                    if with_merged is None and not save_memory:
                        # Give hooks the complete source optimizer before adapting it.
                        # A reset hook can discard an incompatible optimizer altogether.
                        state_dict = load_merged_rank_files(preloaded)
                    else:
                        logger.info(f"Loading from all rank files in {resume_from}; each rank assembles its own shard.")
                        state_dict = self._merge_checkpoint(
                            list(rank_ckpt_files.values()), checkpointer=self.checkpointer, collect_only=True,
                            preloaded=preloaded,
                        )
                    del preloaded
                # Hooks may replace the installed state and release large storages.
                del local_state, aligned

        if trimmed_broadcast_required:
            logger.info("Broadcasting trimmed checkpoint to all ranks.")
            state_dict = state_dict or {}
            state_dict['model'], state_dict['optimizer'] = nnscaler.trimmed_broadcast_merged_state_dict(
                self.model,
                state_dict['model'] if self.local_rank == 0 else None,
                self.optimizer,
                state_dict['optimizer'] if self.local_rank == 0 else None,
                src_rank=self.local_rank0,
                dst_ranks=self.local_ranks,
            )
            remaining_state_dict = self._broadcast_merged_state_dict(
                {k: v for k, v in state_dict.items() if k not in ('model', 'optimizer')}
                if self.local_rank == 0 else None,
                src_rank=self.local_rank0,
                dst_ranks=self.local_ranks,
            )
            if self.local_rank != 0:
                state_dict.update(remaining_state_dict)
            logger.info("Broadcasted trimmed checkpoint to all ranks.")

            # trimmed checkpoint is sharded
            ckpt_save_type = 'sharded'
        else:
            # if it is not a well-formed state_dict (from third party)
            # we will treat it as a merged state_dict
            ckpt_save_type = state_dict.get('train_args', {}) \
                .get('checkpoint', {}) \
                .get('save_type', 'merged')

        if ckpt_save_type == 'reshard' and self.train_args.checkpoint.resume_from.with_merged is None:
            # Automatic migration has the same hook contract as a trimmed merged
            # checkpoint: per-rank tensors, ordinary optimizer groups, and collected
            # source trainer/dataloader metadata. Assemble only this rank's tensors.
            state_dict['model'], state_dict['optimizer'] = _rank_state_dict_parts(
                self.model, state_dict['model'], self.optimizer, state_dict['optimizer'])
            state_dict['train_args']['checkpoint']['save_type'] = 'merged'
            ckpt_save_type = 'sharded'

        self.hook.on_load_checkpoint(self, state_dict)

        if ckpt_save_type == 'merged': # it is a merged state dict
            nnscaler.load_merged_state_dict(
                self.model, state_dict['model'],
                self.optimizer, state_dict['optimizer'],
                )
        elif ckpt_save_type == 'sharded':
            nnscaler.load_sharded_state_dict(
                self.model, state_dict['model'],
                self.optimizer, state_dict['optimizer'],
            )
        elif ckpt_save_type == 'deduped':
            nnscaler.load_deduped_state_dict(
                self.model, state_dict['model'],
                self.optimizer, state_dict['optimizer'],
            )
        elif ckpt_save_type == 'reshard':  # per-rank state dicts of all ranks
            nnscaler.load_from_rank_state_dicts(
                self.model, state_dict['model'],
                self.optimizer, state_dict['optimizer'],
            )
        else:
            raise ValueError(f"Unknown checkpoint type: {ckpt_save_type}")

        if 'lr_scheduler' in state_dict:
            if state_dict['lr_scheduler'] and not self.lr_scheduler:
                raise ValueError("lr_scheduler is not set in the current trainer")
            if self.lr_scheduler:
                self.lr_scheduler.load_state_dict(state_dict['lr_scheduler'])

        if 'dataloader' in state_dict and state_dict['dataloader'] is not None:
            if not self._is_resumable_dataloader():
                raise ValueError("dataloader is not resumable, but checkpoint contains dataloader state")
            if load_from_merged:
                dataloader_states = state_dict['dataloader']
                # only load dataloader state when all ranks have the same state
                # TODO: is this reasonable?
                if all(dataloader_states[i] == dataloader_states[0] for i in range(1, len(dataloader_states))):
                    self.dataloader['train'].load_state_dict(dataloader_states[0])
                    self.dataloader_resumed = True
                else:
                    logger.warning("Dataloader states are not the same across ranks, will use dry run to resume dataloader state.")
                    self.dataloader_resumed = False
            else:
                self.dataloader['train'].load_state_dict(state_dict['dataloader'])
                self.dataloader_resumed = True
        else:
            self.dataloader_resumed = False

        if 'train_status' in state_dict:
            self.train_status = TrainStatus(**state_dict['train_status'])

        # we don't resume rng states when loading merged checkpoint,
        if not load_from_merged:
            self.rng_states_from_resume = state_dict.get('rng_states')  # resumed in _global_batch_iterator()
        else:
            logger.warning("RNG states are not resumed when loading merged checkpoint.")

        self.hook.after_load_checkpoint(self, state_dict)

    def _log_mem_stats(self, tag=None):
        # log minimum free memory over the iteration
        cuda_free, _ = torch.cuda.mem_get_info()
        cuda_gb_free = cuda_free / 1024 / 1024 / 1024
        cuda_gb_allocated = torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
        cuda_gb_reserved = torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024
        ram_gb_used = psutil.virtual_memory().used / 1024 / 1024 / 1024
        torch.cuda.reset_peak_memory_stats()

        self.log_metrics({
            'cuda_gb_allocated': cuda_gb_allocated,
            'cuda_gb_reserved': cuda_gb_reserved,
            'cuda_gb_free': cuda_gb_free,
            'ram_gb_used': ram_gb_used,
         }, tag=tag)

    def _format_metrics(
        self,
        epoch_desc,
        idx,
        metrics: Dict[str, Union[float, int]],
        total_steps: Optional[int] = None,
    ):
        int_format = ''
        float_format = '.3f'
        float_scientific_format = '.3e'
        def _select_format(v):
            if isinstance(v, float):
                if v != 0.0  and (v < 1e-3 or v > 1e3):
                    return float_scientific_format
                else:
                    return float_format
            return int_format
        metrics_str = ', '.join(
            [
                f"{k}={format(v, _select_format(v))}"
                for k, v in metrics.items()
            ]
        )
        if idx is not None:
            if total_steps is None:
                raise ValueError("total_steps is required when idx is specified")
            idx_format = f"0{len(str(total_steps))}d"
            step_str = f'{format(idx, idx_format)}/{total_steps} '
        else:
            step_str = f''
        return f"{epoch_desc}: {step_str}{metrics_str}"

    def _is_resumable_dataloader(self):
        return (
            callable(getattr(self.dataloader['train'], 'state_dict', None)) and
            callable(getattr(self.dataloader['train'], 'load_state_dict', None))
        )

    def _save_checkpoint(self, loss):
        checkpoint_config = self.train_args.checkpoint

        if checkpoint_config.no_save:
            logger.info('Skip saving checkpoint because `no_save` is set to True')
            return

        torch.distributed.barrier()
        logger.info(f"Saving checkpoint after {self.train_status.finished_train_steps} steps with loss={loss:.3f}.")
        save_dir = Path(checkpoint_config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        epoch, offset = self._epoch_and_offset(self.train_status.finished_train_steps)
        # if we are exactly at an epoch boundary, the epoch that just finished is the previous one
        current_epoch = epoch - 1 if offset == 0 else epoch

        if checkpoint_config.save_type == 'sharded':
            model_state_dict = self.model.state_dict()
            optimizer_state_dict = self.optimizer.state_dict()
        elif checkpoint_config.save_type == 'deduped':
            model_state_dict, optimizer_state_dict = nnscaler.deduped_state_dict(
                self.model, self.optimizer
            )
        elif checkpoint_config.save_type == 'merged':
            raise ValueError("merged checkpoint is not supported for saving")
        else:
            raise ValueError(f"Unknown checkpoint type: {checkpoint_config.save_type}")

        state_dict = {
            'model': model_state_dict,
            'optimizer': optimizer_state_dict,
            'lr_scheduler': self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            'train_status': asdict(self.train_status),
            'train_args': self.train_args.to_dict(),
            'rng_states': self._get_rng_states(),
            'rank': self.rank,
            'nnscaler': nnscaler.__version__,
        }

        self.train_args.compute_config._omit_checkpoint_defaults(state_dict['train_args']['compute_config'])
        if self._is_resumable_dataloader():
            state_dict['dataloader'] = self.dataloader['train'].state_dict()  # problematic

        self.hook.on_save_checkpoint(self, state_dict)

        ckpt_file = save_dir / self.checkpointer.get_checkpoint_file_path(
            epoch=current_epoch,
            step=self.train_status.finished_train_steps,
            rank=self.rank,
        )
        logger.info(f"Saving checkpoint to {str(ckpt_file.parent)}")
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        self.checkpointer.save(state_dict, ckpt_file)

        # save last
        if checkpoint_config.save_last:
            logger.info(f"Saving checkpoint as the last checkpoint.")

            self.checkpointer.copy_for_rank(
                ckpt_file.parent,
                save_dir / self.checkpointer.get_last_dir_name(),
                self.rank,
                checkpoint_config.symlink_best_and_last
            )

        # save best
        if checkpoint_config.save_best and loss <= self.train_status.best_loss:
            logger.info(f"Best loss updated: {self.train_status.best_loss:.3f} -> {loss:.3f}")
            logger.info(f"Saving checkpoint as the best checkpoint.")

            self.checkpointer.copy_for_rank(
                ckpt_file.parent,
                save_dir / self.checkpointer.get_best_dir_name(),
                self.rank,
                checkpoint_config.symlink_best_and_last
            )

        torch.distributed.barrier()
        # remove old checkpoints
        # only the first rank in the group will do the job
        if self.rank % self.local_world_size == 0:
            try:
                self._expire_checkpoints()
            except Exception as e:
                logger.warning('Error when removing old checkpoints: %s. Will try later.', e)

        torch.distributed.barrier()

    @classmethod
    def _get_dependent_dirs(cls, ckpt_dir):
        target_dirs = set()
        for p in Path(ckpt_dir).glob('*'):
            if p.is_symlink():
                target_dirs.add(p.resolve().parent.name)
        return target_dirs

    def _expire_checkpoints(self):
        if not self.train_args.checkpoint.keep_last_n_checkpoints:  # keep all
            return

        save_dir = Path(self.train_args.checkpoint.save_dir)
        checkpoints = [
            p.name for p in save_dir.glob('*')
            if p.is_dir() and p.name not in [
                self.checkpointer.get_best_dir_name(),
                self.checkpointer.get_last_dir_name()
            ]
        ]
        if len(checkpoints) <= self.train_args.checkpoint.keep_last_n_checkpoints:
            return

        # (step, ckpt_name) pairs
        checkpoint_info = [(int(p.split('-')[1]), p) for p in checkpoints]
        # map from ckpt_name to step
        checkpoint_info_map = {p[1]: p[0] for p in checkpoint_info}
        checkpoint_info.sort()
        expire_list = [c[1] for c in checkpoint_info[:-self.train_args.checkpoint.keep_last_n_checkpoints]]

        best_ckpt = save_dir / self.checkpointer.get_best_dir_name()
        last_ckpt = save_dir / self.checkpointer.get_last_dir_name()
        for ckpt_dir in [best_ckpt, last_ckpt]:
            if not ckpt_dir.exists():
                continue
            for ckpt_name in self._get_dependent_dirs(ckpt_dir):
                if ckpt_name in expire_list:
                    expire_list.remove(ckpt_name)
                    logger.info('Keep old checkpoint `%s` because it is symbol linked in best or last.', ckpt_name)

        for ckpt_name in expire_list:
            logger.info('Removing old checkpoint: %s', ckpt_name)
            self.hook.on_expire_checkpoint(self, checkpoint_info_map[ckpt_name], save_dir / ckpt_name)
            try:
                shutil.rmtree(save_dir / ckpt_name)
            except FileNotFoundError:
                # may have been removed by other processes (when the storage is shared)
                pass
            except Exception as e:
                logger.warning('Error when expiring checkpoint `%s`: %s. Will try later.', ckpt_name, e)

    def _steps_to_consume(self, num_microbatches: int, start_step: int) -> int:
        """Number of train steps needed to consume ``num_microbatches`` microbatches,
        starting at global train step ``start_step``, following the update_freq schedule.
        """
        return StepwiseConfig.steps_to_consume(self.train_args.update_freq, num_microbatches, start_step)

    def _get_train_steps_per_epoch(self) -> Dict[int, int]:
        return StepwiseConfig.steps_per_period(
            self.train_args.update_freq,
            len(self.dataloader['train']),
            max_periods=self.train_args.max_epochs,
            max_total_steps=self.train_args.max_train_steps,
        )

    def _get_steps_of_epochs(self, end_epoch: int) -> int:
        """Number of train steps needed to consume all microbatches in epochs [0, end_epoch)."""
        return StepwiseConfig.sum_value(self.total_train_steps_per_epoch, 0, end_epoch)

    def _epoch_start_step(self, epoch: int) -> int:
        """Global train step at the start of ``epoch``."""
        return StepwiseConfig.sum_value(self.total_train_steps_per_epoch, 0, epoch)

    def _steps_in_epoch(self, epoch: int) -> int:
        """Number of train steps in ``epoch``."""
        return StepwiseConfig.value_at(self.total_train_steps_per_epoch, epoch)

    def _epoch_and_offset(self, finished_steps: int) -> tuple[int, int]:
        """Map a global finished-step count to ``(epoch, offset_within_epoch)``."""
        return StepwiseConfig.step_and_offset(self.total_train_steps_per_epoch, finished_steps, 0)

    def _global_batch_iterator(self, num_skip_first=0, stage='train', start_step=0):
        if stage == 'train':
            if self.dataloader_resumed or num_skip_first == 0:
                logger.info(f'Trainer resumes dataloader directly.')
                # if the checkpoint stops at the end of an epoch,
                # the rng states must be resumed before creating iterator
                # because `DataLoader.__iter__()` uses the rng (dunno why),
                # and the previous run had not call it yet
                self._try_resume_rng_states()
                it = iter(self.dataloader[stage])
            else:  # dry run until reach the desired batch.
                logger.info(f'Trainer try to resume dataloader for {stage} stage with {num_skip_first}.')
                it = iter(self.dataloader[stage])
                # number of microbatches consumed by the skipped steps (variable freq aware)
                n_skip_micro = sum(
                    self.train_args.update_freq_at(start_step + i)
                    for i in range(num_skip_first)
                )
                for _ in range(n_skip_micro):
                    _sample = next(it)
                # if the checkpoint stops in the middle of an epoch,
                # the rng states must be resumed before loading the first batch, which depends on the rng;
                # and must be resumed after skipping unused batches, which will affect the rng
                self._try_resume_rng_states()
        else:
            # for validation and test, we don't need to resume rng states
            it = iter(self.dataloader[stage])

        step_idx = start_step + num_skip_first
        target = self.train_args.update_freq_at(step_idx)
        samples = []
        for sample in it:
            sample = self._fix_input(sample)
            samples.append(sample)
            if len(samples) == target:
                yield samples
                samples = []
                step_idx += 1
                target = self.train_args.update_freq_at(step_idx)
        if samples:
            yield samples

    def aggregate_outputs(self, loss_outputs, sync_group) -> AggregatedOutputs:
        # loss is the first element of the output (or the only element)
        return AggregatedOutputs.aggregate(
            loss_outputs, sync_group=sync_group,
            loss_fn=lambda loss: loss if isinstance(loss, torch.Tensor) else loss[0]
        )

    def _fix_batches(self, batches, target_freq):
        num_batches = len(batches)
        is_dummy_batch = [False] * num_batches
        if num_batches < target_freq:
            gap = target_freq - num_batches
            is_dummy_batch += [True] * gap
            batches += [self.dummy_input] * gap
        return batches, is_dummy_batch

    @torch.no_grad()
    def _check_grad_cross_devices_correctness(self):
        # if ZeRO is enabled, will check the gradient cross each ZeRO group.
        # if ZeRO is not enabled, will check the gradient cross each nnscaler scale unit.
        def get_optimizer_sync_group():
            # if ZeRO is enabled, `compute_config.optimizer_dedup_group_size` is the ZeRO group size,
            # return the corresponding rank list and device group cross ZeRO groups, parallel to the current rank,
            # if ZeRO is not enabled, `compute_config.optimizer_dedup_group_size` is the plan_ngpus,
            # return the corresponding rank list and device group cross scale units, parallel to the current rank.
            rank = torch.distributed.get_rank()
            group_size = self.train_args.compute_config.optimizer_dedup_group_size
            runtime_ngpus = self.train_args.compute_config.runtime_ngpus

            # group_size equal to runtime_ngpus means one of:
            #   1. ZeRO is enabled and ZeRO group number is 1
            #   2. ZeRO is not enabled and nnscaler scale unit number is 1
            # in these cases, the gradient of one parameter/sub-parameter have only one copy,
            # so there is not need to check the gradient consistent cross rank.
            if group_size == runtime_ngpus:
                return [rank], None

            from nnscaler.runtime.device import DeviceGroup
            # make sure all needed device groups have been created to make safe
            DeviceGroup().get_groups([
                list(range(i, runtime_ngpus, group_size)) for i in range(group_size)
            ])
            rank_list = list(range(rank % group_size, runtime_ngpus, group_size))
            return rank_list, DeviceGroup().get_group(rank_list)

        rank_list, sync_group = get_optimizer_sync_group()

        if sync_group is None:
            return

        params_info_for_gnorm = self.model.parameters_for_calc_gnorm()
        tidx2param = {}
        for r_idx, params_info in enumerate(params_info_for_gnorm):
            for p_idx, param in enumerate(params_info.params):
                # each param is the `Bucket._param_for_optimizer` of one of reducer's bucket,
                # r_idx is the index of the reducer, p_idx is the index of the bucket.
                tidx2param[(r_idx, p_idx)] = param
        tidx2grad = {k: v.grad for k, v in sorted(tidx2param.items(), key=lambda item: item[0])}

        def get_grad_metric(grad: torch.Tensor):
            mean, max, min, norm = grad.float().mean().item(), grad.max().item(), grad.min().item(), grad.float().norm().item()
            return mean, max, min, norm

        # check gradient metric: (mean, max, min, norm)
        tidx2metric = {k: get_grad_metric(v) for k, v in tidx2grad.items()}
        tidx2ranks_metric = [None for _ in range(len(rank_list))]
        torch.distributed.all_gather_object(tidx2ranks_metric, tidx2metric, group=sync_group)

        def is_consistent(m1, m2, delta=1e-6):
            # refer to Fairseq's approach, we don't check the completely equal here
            # to ignore the precision loss due to communication.
            abs_diff = abs(m1 - m2)
            return abs_diff / (abs(m1) + delta) < delta

        # check if all the gradient metric gathered from other rank is consistent with corrent rank
        grad_consistent = True
        for _tidx2metric in tidx2ranks_metric:
            for tidx, metric in tidx2metric.items():
                check_result = [is_consistent(m1, m2) for m1, m2 in zip(_tidx2metric[tidx], metric)]
                if not all(check_result):
                    grad_consistent = False
                    break

        if not grad_consistent:
            pretty_detail = []
            header = "rank mean{:6} max{:7} min{:7} norm{:7}".format("", "", "", "")
            line = "-" * 80
            for tidx, _ in tidx2metric.items():
                pretty_detail.extend([line, f"reducer {tidx[0]} bucket {tidx[1]}", line, header])
                for r, _tidx2metric in zip(rank_list, tidx2ranks_metric):
                    pretty_detail.append("{:4d} {:10.6f} {:10.6f} {:10.6f} {:10.6f}".format(r, *_tidx2metric[tidx]))
                pretty_detail.append(line)
            pretty_detail = "\n".join(pretty_detail)

            error_detail = "grad metric detail across the workers:\n{}\n".format(pretty_detail)
            raise RuntimeError(
                "Fatal error: gradients are inconsistent between workers. "
                + "\n"
                + "=" * 80
                + "\n{}\n".format(error_detail)
                + "=" * 80
            )

    def _train(self):
        logger.info('Training...')
        # reset peak memory stats before training
        # So that we can get accurate peak memory usage for each step
        torch.cuda.reset_peak_memory_stats()

        if self.train_status.finished_train_steps >= self.max_train_steps:
            logger.info(f"Training is skipped: already done, finished_train_steps={self.train_status.finished_train_steps} >= max_train_steps={self.max_train_steps}.")
            return

        start_epoch = self._epoch_and_offset(self.train_status.finished_train_steps)[0]

        self.hook.on_train_start(self)

        with self.profiler:
            for epoch in range(start_epoch, self.train_args.max_epochs or sys.maxsize):
                # TODO: make sure set_epoch doesn't have negative effect when called multiple times (i.e. when resuming)
                if hasattr(self.dataloader['train'], 'set_epoch'):
                    self.dataloader['train'].set_epoch(epoch)
                elif hasattr(self.dataloader['train'].sampler, 'set_epoch'):
                    self.dataloader['train'].sampler.set_epoch(epoch)

                torch.distributed.barrier()

                self.hook.on_epoch_start(self, epoch)
                self._train_epoch(epoch)
                self.hook.on_epoch_end(self, epoch)

                if self.lr_scheduler and self.train_args.lr_scheduler.interval == 'epoch':
                    self.lr_scheduler.step()

                if self.train_args.max_train_steps and self.train_status.finished_train_steps >= self.train_args.max_train_steps:
                    logger.info(f"Reached max train steps({self.train_args.max_train_steps}): Training is done.")
                    break

            else:  # not break from for loop, which means not finished with max_train_steps
                # finished with max_epochs
                logger.info(f"Reached max_epochs({self.train_args.max_epochs}): Training is done.")

        self.hook.on_train_end(self)
        torch.distributed.barrier()

    def _validate_and_save(self, step_stat: _StepStat):
        if self.dataloader['val'] is None:
            self._save_checkpoint(step_stat.train_loss)
            return

        if step_stat.val_loss is None:
            self._validate(step_stat)  # will update step_stat.val_loss internally

        loss = step_stat.val_loss
        self._save_checkpoint(loss)
        if self.train_status.best_loss > loss:
            self.train_status.best_loss = loss

    def _validate(self, step_stat: _StepStat):
        if self.dataloader['val'] is None:
            logger.info('No val dataset specified. Use train_loss as val_loss.')
            step_stat.val_loss = step_stat.train_loss
            return step_stat.val_loss

        logger.info(f"Validating...")
        data_iter = enumerate(self._global_batch_iterator(stage='val'))
        if self.rank == 0:
            total_val_steps_per_epoch = self._steps_to_consume(len(self.dataloader['val']), 0)
            data_iter = tqdm(
                data_iter,
                total=total_val_steps_per_epoch,
                initial=0,
                desc=f'Validating',
                disable=not self.train_args.enable_progress_bar,
            )

        loss_sum = 0.0
        batches_count = 0

        self.hook.on_val_start(self)
        val_start_at = time.perf_counter()
        for idx, batches in data_iter:
            if self.train_args.max_val_steps and idx >= self.train_args.max_val_steps:
                break

            num_batches = len(batches)
            batches, _ = self._fix_batches(batches, self.train_args.update_freq_at(idx))

            self.model.eval()
            with torch.inference_mode():
                self.hook.on_val_step_start(self, batches[:num_batches])
                losses = self.model.infer_step(batches)
                self.hook.on_val_step_end(self, losses[:num_batches])

            aggregate_outputs = self.train_args.resolved_aggregate_outputs_fn or self.aggregate_outputs
            aggregated_outputs = aggregate_outputs(losses[:num_batches], self.sync_group)
            self.hook.after_aggregate_val_step_outputs(
                self, aggregated_outputs,
                aggregated_outputs.loss_sum / aggregated_outputs.num_batches,
            )
            loss_sum += aggregated_outputs.loss_sum
            batches_count += aggregated_outputs.num_batches

        val_wall = time.perf_counter() - val_start_at
        # update train status
        loss = loss_sum / batches_count
        self.hook.on_val_end(self, loss)

        step_stat.val_loss = loss
        val_metrics = {'val_loss': loss, 'val_wall': val_wall}
        self.hook.before_log_val_metrics(self, val_metrics)
        self.log_metrics(val_metrics, tag='val')
        if self.rank == 0 and self.train_args.enable_log_progress:
            logger.info(self._format_metrics(f'Validation', None, asdict(step_stat)))
        return step_stat.val_loss

    def _train_epoch(self, epoch: int) -> None:
        VAL_STATUS_NO = 0     # not validated or saved
        VAL_STATUS_VAL = 1    # validated but not saved
        VAL_STATUS_SAVE = 2   # validated and saved
        has_validated = VAL_STATUS_NO   # 3 states

        epoch_start_step = self._epoch_start_step(epoch)
        resume_from_idx = self.train_status.finished_train_steps - epoch_start_step
        data_iter = enumerate(self._global_batch_iterator(resume_from_idx, start_step=epoch_start_step))

        max_epoch = self._epoch_and_offset(self.max_train_steps)[0]
        ndigits = len(str(max_epoch))
        epoch_format = f"0{ndigits}d"
        epoch_desc = f'Epoch {format(epoch, epoch_format)}'
        total_steps = self._steps_in_epoch(epoch)

        if self.rank == 0:
            data_iter = tqdm(
                data_iter,
                total=total_steps,
                initial=resume_from_idx,
                desc=epoch_desc,
                disable=not self.train_args.enable_progress_bar,
            )

        step_stat: Optional[_StepStat] = None
        for i, batches in data_iter:
            idx = i + resume_from_idx
            self.hook.on_step_start(self, epoch, idx)

            step_start_at = time.perf_counter()
            step_stat = _StepStat()
            step_metrics = {}
            has_validated = VAL_STATUS_NO
            num_batches = len(batches)
            current_freq = self.train_args.update_freq_at(epoch_start_step + idx)
            batches, is_dummy_batch = self._fix_batches(batches, current_freq)

            self.model.train()

            self.hook.before_zero_grad(self)
            self.optimizer.zero_grad()
            self.hook.after_zero_grad(self)

            self.hook.on_train_step_start(self, batches[:num_batches])

            losses = self.model.train_step(batches, is_dummy_batch)

            self.hook.on_train_step_end(self, losses[:num_batches])

            aggregate_outputs = self.train_args.resolved_aggregate_outputs_fn or self.aggregate_outputs
            aggregated_outputs = aggregate_outputs(losses[:num_batches], self.sync_group)
            if self.train_args.optimizer.loss_reduction == 'mean':
                loss = aggregated_outputs.loss_sum / aggregated_outputs.num_batches
            elif self.train_args.optimizer.loss_reduction == 'per-token-mean':
                if not aggregated_outputs.num_tokens:
                    raise RuntimeError("`aggregate_outputs` doesn't set `num_tokens` field")
                loss = aggregated_outputs.loss_sum / aggregated_outputs.num_tokens
            else:
                loss = aggregated_outputs.loss_sum
            step_stat.train_loss = loss
            self.hook.after_aggregate_train_step_outputs(self, aggregated_outputs, loss)

            self.hook.before_sync_grad(self)
            # `sync_shard_grad` is no-op if the whole model is parallelized
            #  because syncing grad in end2end model is done in `_train_step`.
            self.optimizer.sync_shard_grad()
            self.hook.after_sync_grad(self)

            # scale gradients
            multiplier = self.train_args.optimizer.grad_reduce_divisor or self.train_args.scaling_factor
            if self.train_args.optimizer.grad_reduction == 'sum':
                # do nothing. `multiplier` is already correct
                pass
            elif self.train_args.optimizer.grad_reduction == 'mean':
                if not aggregated_outputs.num_batches:
                    raise RuntimeError("`aggregate_outputs` doesn't set `num_batches` field")
                multiplier /= aggregated_outputs.num_batches
            else:
                assert self.train_args.optimizer.grad_reduction == 'per-token-mean'
                if not aggregated_outputs.num_tokens:
                    raise RuntimeError("`aggregate_outputs` doesn't set `num_tokens` field")
                multiplier /= aggregated_outputs.num_tokens
            self.optimizer.scale_grads(multiplier)

            # check gradient sync & scale correctness
            if self.train_args.debug.check_gradient_sync_cross_devices:
                self._check_grad_cross_devices_correctness()

            # clip gradients
            self.hook.before_gnorm_clip(self)
            if self.train_args.optimizer.clip_gnorm:
                step_stat.gnorm = self.optimizer.clip_gnorm(self.train_args.optimizer.clip_gnorm)
            else:
                step_stat.gnorm = self.optimizer.clip_gnorm()
            self.hook.after_gnorm_clip(self, step_stat.gnorm)
            step_stat.gnorm = step_stat.gnorm.item()

            # update parameters
            step_stat.lr = self.optimizer.param_groups[0]['lr']  # only log the first group's lr
            self.hook.before_optimizer_step(self)
            self.optimizer.step()
            self.hook.after_optimizer_step(self)
            if self.lr_scheduler and self.train_args.lr_scheduler.interval == 'step':
                self.lr_scheduler.step()

            self.train_status.finished_train_steps += 1
            self._log_mem_stats(tag='train')
            step_metrics = {k:v for k, v in asdict(step_stat).items() if v is not None}
            step_metrics['train_wall'] = time.perf_counter() - step_start_at
            step_metrics['loss'] = step_metrics['train_loss']
            self.hook.before_log_train_metrics(self, step_metrics, aggregated_outputs)
            self.log_metrics(step_metrics, tag='train')
            if self.rank == 0:
                data_iter.set_postfix(step_metrics)
                if self.train_args.enable_log_progress \
                    and self.train_status.finished_train_steps % self.train_args.log_progress_every_n_train_steps == 0:
                    logger.info(self._format_metrics(epoch_desc, idx + 1, step_metrics, total_steps))
                    step_metrics = {}

            self.hook.on_step_end(self, epoch, idx, step_metrics, aggregated_outputs)

            # step the profiler before validation and checkpointing
            self.profiler.step()

            # validate and save checkpoint
            if self.train_args.checkpoint.every_n_train_steps and \
                self.train_status.finished_train_steps % self.train_args.checkpoint.every_n_train_steps == 0:
                self._validate_and_save(step_stat)
                has_validated = VAL_STATUS_SAVE

            # max_train_steps is reached
            if self.train_status.finished_train_steps >= self.max_train_steps:
                if step_metrics and self.train_args.enable_log_progress:
                    logger.info(self._format_metrics(epoch_desc, idx + 1, step_metrics, total_steps))
                    step_metrics = {}
                if not has_validated:
                    self._validate_and_save(step_stat)
                    has_validated = VAL_STATUS_SAVE
                if self.rank == 0:
                    # disable refresh the progress bar to avoid redundant progress bar
                    data_iter.leave = False
                    data_iter.close()
                break

            if not has_validated and self.train_args.val_every_n_train_steps and \
                self.train_status.finished_train_steps % self.train_args.val_every_n_train_steps == 0:
                self._validate(step_stat)
                has_validated = VAL_STATUS_VAL

            # time.sleep(1)
        else:
            # Do per-epoch operations here.
            # if the loop exits with `break` (max_train_steps is reached)
            # those operations have done in the loop
            if step_stat is None:
                return  # no train step runs. Nothing to do.
            if has_validated < VAL_STATUS_SAVE \
                and self.train_args.checkpoint.every_n_epochs \
                and (epoch + 1) % self.train_args.checkpoint.every_n_epochs == 0:
                self._validate_and_save(step_stat)
                has_validated = VAL_STATUS_SAVE
            if not has_validated and self.train_args.val_every_n_epochs \
                and (epoch + 1) % self.train_args.val_every_n_epochs == 0:
                self._validate(step_stat)
                has_validated = VAL_STATUS_VAL

    def _get_rng_states(self) -> dict[str, torch.Tensor]:
        return {
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state(),
        }

    def _try_resume_rng_states(self) -> None:
        # assuming hooks do not use rng
        if self.rng_states_from_resume is not None:
            if self.rng_states_from_resume.get('torch') is not None:
                torch.set_rng_state(self.rng_states_from_resume['torch'])
            if self.rng_states_from_resume.get('torch_cuda') is not None:
                torch.cuda.set_rng_state(self.rng_states_from_resume['torch_cuda'])
            self.rng_states_from_resume = None
