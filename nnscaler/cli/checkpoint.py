#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
This script provides command-line utilities for checkpoint operations:
1. Merge per-rank checkpoints into a single file or sharded `.index` checkpoint
   (supports single process, explicit `--num-workers`/`--worker-id`, or `torchrun`):
    python -m nnscaler.cli.checkpoint merge <source_dir> <output.ckpt.index> [--model-only] [--max-shard-size 4GB]
    python -m nnscaler.cli.checkpoint merge <source_dir> <output.ckpt.index> --num-workers 4 --worker-id 0
    torchrun --nproc_per_node=4 -m nnscaler.cli.checkpoint merge <source_dir> <output.ckpt.index>
2. Distribute a merged checkpoint or directory containing per-rank checkpoints into sharded per-rank checkpoints:
    python -m nnscaler.cli.checkpoint distribute <from> <to> -f <trainer args yml> <optional other trainer args>

This script only for command line.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib
import json
import logging
import os
import sys
from pathlib import Path

import torch
import torch.distributed

import nnscaler
from nnscaler.cli.trainer import Trainer, TrainerArgs
from nnscaler.cli.serialization import Checkpointer, IndexCheckpointFormat, register_serialization_runner
from nnscaler.parallel import _merge_state_dicts, _trim_module_merged_state_dict, _trim_optimizer_merged_state_dict
from nnscaler.runtime.checkpoint import _LazyRegion, _align_merged_optimizer_state, _finalize_optimizer_layout
from nnscaler.runtime.io import MappedTensorDeallocator
from nnscaler.utils import is_running_distributed, load_type


logger = logging.getLogger(__name__)


def _patch_distributed():
    groups = {}

    def is_initialized():
        return bool(groups)

    torch.distributed.is_initialized = is_initialized

    def init_process_group(*args, **kwargs):
        world_size = int(os.environ['WORLD_SIZE'])
        groups[None] = list(range(world_size))

    def get_rank(group=None):
        if group not in groups:
            raise ValueError(f"Unknown group: {group}")
        try:
            return groups[group].index(int(os.environ['RANK']))
        except ValueError:
            return -1

    def get_world_size(group=None):
        if group not in groups:
            raise ValueError(f"Unknown group: {group}")
        return len(groups[group])

    def get_backend(group=None):
        if group not in groups:
            raise ValueError(f"Unknown group: {group}")
        # Offline groups use the simulated new_group path, not NCCL split.
        return 'mock'

    def new_group(ranks=None, *args, **kwargs):
        world_size = int(os.environ['WORLD_SIZE'])
        if ranks is None or len(ranks) == world_size:
            return
        group_id = tuple(sorted(ranks))
        if group_id in groups:
            return group_id
        groups[group_id] = ranks
        return group_id

    torch.distributed.get_rank = get_rank
    torch.distributed.get_world_size = get_world_size
    torch.distributed.get_backend = get_backend
    torch.distributed.init_process_group = init_process_group
    torch.distributed.destroy_process_group = lambda: None
    torch.distributed.new_group = new_group
    torch.distributed.barrier = lambda *args, **kwargs: None
    torch.distributed.all_gather = lambda *args, **kwargs: None
    torch.distributed.broadcast_object_list = lambda *args, **kwargs: None


def _trim_merged_checkpoint(train_args: TrainerArgs, merged_state_dict, rank: int):
    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = '0'
    os.environ['WORLD_SIZE'] = str(train_args.compute_config.runtime_ngpus)
    os.environ['GROUP_RANK'] = str(rank)
    os.environ['LOCAL_WORLD_SIZE'] = '1'
    os.environ['TORCHELASTIC_RUN_ID'] = '0' # fake torchrun env

    sharded_state_dict = {k: v for k, v in merged_state_dict.items()}

    trainer = Trainer(train_args=train_args)
    # enforce run mode to load module and optimizer
    trainer.train_args.run_mode = 'run'
    trainer._setup()

    sharded_state_dict['model'] = _trim_module_merged_state_dict(
        trainer.model, merged_state_dict['model'],
        device='cpu'
    )
    sharded_state_dict['optimizer'] = _trim_optimizer_merged_state_dict(
        trainer.model, trainer.optimizer._extra_state,
        _align_merged_optimizer_state(trainer.optimizer, merged_state_dict['optimizer']),
        device='cpu'
    )
    _finalize_optimizer_layout(trainer.optimizer, sharded_state_dict['optimizer'])
    sharded_state_dict['train_args'] = train_args.to_dict()
    sharded_state_dict['train_args'].setdefault('checkpoint', {})['save_type'] = 'sharded'
    # discard rng_states for merged state dict
    sharded_state_dict.pop('rng_states', None)
    if 'dataloader' in sharded_state_dict and sharded_state_dict['dataloader'] is not None:
        # keep dataloader state only when all ranks have the same state
        dataloader_states = sharded_state_dict['dataloader']
        if all(dataloader_states[i] == dataloader_states[0] for i in range(1, len(dataloader_states))):
            sharded_state_dict['dataloader'] = dataloader_states[0]
        else:
            sharded_state_dict.pop('dataloader')

    # make it sharded checkpoint
    for module_path, m in trainer.model.named_modules():
        prefix = module_path + '.' if module_path else ''
        if isinstance(m, nnscaler.ParallelModule):
            m._add_extra_state(sharded_state_dict['model'], prefix)
    return sharded_state_dict


def _distribute_checkpoint(train_args: TrainerArgs, from_: str, to_: str):
    nnscaler.utils.set_default_logger_level(level=logging.INFO)
    _patch_distributed()
    resume_from = Path(from_)
    save_to = Path(to_)
    save_to.mkdir(parents=True, exist_ok=True)
    checkpointer = train_args.create_checkpointer()

    if resume_from.is_file():
        state_dict = checkpointer.load(resume_from, device='cpu')
        if convert_fn := train_args.checkpoint.resolved_convert_fn:
            state_dict = convert_fn(state_dict)
    else:
        ckpt_files = checkpointer.list_checkpoints(resume_from)
        rank_ckpt_files = {int(f.stem): f for f in ckpt_files if f.stem.isdigit()}
        if set(rank_ckpt_files.keys()) != set(range(len(rank_ckpt_files))):
            raise ValueError(f"Checkpoint files in {resume_from} are not complete: {rank_ckpt_files.keys()}")
        state_dict = Trainer._merge_checkpoint(list(rank_ckpt_files.values()), checkpointer=checkpointer)

    for i in range(train_args.compute_config.runtime_ngpus):
        sharded_state_dict = _trim_merged_checkpoint(train_args, state_dict, i)
        checkpointer.save_for_rank(sharded_state_dict, save_to, i)

    checkpointer.flush()


def _list_rank_files(source: Path, checkpointer: Checkpointer) -> list[Path]:
    ckpt_files = checkpointer.list_checkpoints(source)
    rank_files = {int(f.stem): f for f in ckpt_files if f.stem.isdigit()}
    if not rank_files or set(rank_files.keys()) != set(range(len(rank_files))):
        raise ValueError(f"Checkpoint files in {source} are not complete: {rank_files.keys()}")
    return [rank_files[r] for r in range(len(rank_files))]


def _assign_shards(tasks: list[tuple[Path, dict, int, bool]], world_size: int) -> list[list[int]]:
    # Assign largest shards first using a (assigned_bytes, rank) min-heap.
    # Ties break by rank id so every worker computes the exact same schedule.
    loads = [(0, rank) for rank in range(world_size)]
    assignments: list[list[int]] = [[] for _ in range(world_size)]
    for i in sorted(range(len(tasks)), key=lambda idx: tasks[idx][2], reverse=True):
        used, rank = loads[0]
        assignments[rank].append(i)
        heapq.heapreplace(loads, (used + tasks[i][2], rank))
    return assignments


def _evict_tensors(deallocator: MappedTensorDeallocator, obj, seen: set[int] | None = None) -> None:
    if seen is None:
        seen = set()
    if isinstance(obj, torch.Tensor):
        tid = id(obj)
        if tid not in seen:
            seen.add(tid)
            deallocator.evict(obj)
    elif isinstance(obj, _LazyRegion):
        for src in obj.sources:
            _evict_tensors(deallocator, src, seen)
    elif isinstance(obj, dict):
        for v in obj.values():
            _evict_tensors(deallocator, v, seen)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            _evict_tensors(deallocator, v, seen)


def _build_src_checkpointer(
    src_serializer: str | None, src_serializer_args: str | None, init_module: str | None,
) -> Checkpointer:
    if init_module:
        importlib.import_module(init_module)
    serializer = src_serializer
    if serializer and '.' in serializer and serializer not in Checkpointer.REGISTERED_RUNNERS:
        runner_cls = load_type(serializer)
        register_serialization_runner(runner_cls)
        serializer = runner_cls.name
    parsed_args = None
    if src_serializer_args is not None:
        parsed_args = json.loads(src_serializer_args)
        if not isinstance(parsed_args, dict):
            raise ValueError("--src-serializer-args must be a JSON object")
    return Checkpointer(serializer=serializer, serializer_args=parsed_args)


def _compute_shard_token(files: list[Path], *, model_only: bool, max_shard_size: int) -> str:
    """Deterministic short token from source checkpoint files so shard names never collide across runs."""
    h = hashlib.sha256()
    h.update(f'{int(model_only)}:{max_shard_size}\n'.encode())
    for f in files:
        st = f.stat()
        h.update(f'{f.name}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()[:8]


def _validate_runtime_ngpus(source: Path, num_files: int, state: dict) -> None:
    runtime_ngpus = state.get('train_args', {}).get('compute_config', {}).get('runtime_ngpus')
    if runtime_ngpus is not None and num_files != runtime_ngpus:
        raise ValueError(
            f"Incomplete rank checkpoints in {source}: expected {runtime_ngpus} ranks, got {num_files}"
        )


@torch.no_grad()
def _merge_to_index(
    source: Path,
    output: Path,
    *,
    src_checkpointer: Checkpointer,
    model_only: bool,
    max_shard_size: int,
    worker_id: int,
    num_workers: int,
) -> None:
    _, save_part = IndexCheckpointFormat.resolve_part_handlers(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    files = _list_rank_files(source, src_checkpointer)
    state = Trainer._merge_checkpoint(
        files, model_only=model_only, checkpointer=src_checkpointer, collect_only=True,
    )
    _validate_runtime_ngpus(source, len(files), state)
    deallocator = MappedTensorDeallocator()
    deallocator.register((state['model'], state.get('optimizer')))
    state['model'], optimizer = _merge_state_dicts(state['model'], state.get('optimizer'), lazy=True)
    if not model_only:
        state['optimizer'] = optimizer
        state['train_args']['checkpoint']['save_type'] = 'merged'

    shard_token = _compute_shard_token(files, model_only=model_only, max_shard_size=max_shard_size)
    index, tasks = IndexCheckpointFormat.plan_shards(state, output, max_shard_size, shard_token=shard_token)
    my_indices = _assign_shards(tasks, num_workers)[worker_id] if num_workers > 1 else list(range(len(tasks)))
    written: list[Path] = []
    try:
        for idx in my_indices:
            shard_path, part, est_bytes, materialize_required = tasks[idx]
            if est_bytes > max_shard_size:
                logger.warning(
                    "Checkpoint shard %s is %d bytes, exceeding max_shard_size=%d bytes.",
                    shard_path, est_bytes, max_shard_size,
                )
            written.append(shard_path)
            IndexCheckpointFormat.save_shard(
                part, shard_path, save_part, materialize_required=materialize_required,
            )
            if materialize_required:
                _evict_tensors(deallocator, part)
    except BaseException:
        for shard_path in written:
            shard_path.unlink(missing_ok=True)
        raise

    if worker_id == 0:
        IndexCheckpointFormat.write_index(output, index)


def _merge_checkpoint(argv):
    parser = argparse.ArgumentParser(
        description="Merge per-rank checkpoints into a single file or sharded .index checkpoint"
    )
    parser.add_argument('source', type=Path, help='Directory containing per-rank checkpoint files')
    parser.add_argument('output', type=Path, help='Output checkpoint file (use .<suffix>.index for sharded/multi-worker output)')
    parser.add_argument('--model-only', action='store_true', help='Merge model weights only')
    parser.add_argument('--max-shard-size', type=str, default=None, help='Target shard size for .index output (default 4GB; bare numbers default to binary MB)')
    parser.add_argument('--src-serializer', type=str, default=None, help='SerializationRunner name or fully-qualified class path for reading source checkpoints')
    parser.add_argument('--src-serializer-args', type=str, default=None, help='JSON dict of keyword arguments for --src-serializer')
    parser.add_argument('--init-module', type=str, default=None, help='Module to import before loading checkpoints (e.g. to register custom formats/runners)')
    parser.add_argument('--num-workers', type=int, default=None, help='Total number of workers (for standalone multi-process/multi-node merge)')
    parser.add_argument('--worker-id', type=int, default=None, help='0-based worker index in [0, num-workers)')
    args = parser.parse_args(argv)

    max_shard_size = IndexCheckpointFormat.parse_size(args.max_shard_size or '4GB')
    src_checkpointer = _build_src_checkpointer(args.src_serializer, args.src_serializer_args, args.init_module)

    if args.num_workers is not None or args.worker_id is not None:
        if args.num_workers is None:
            raise ValueError("--num-workers must be specified when --worker-id is given")
        num_workers = args.num_workers
        worker_id = 0 if (args.worker_id is None and num_workers == 1) else args.worker_id
    elif is_running_distributed() and int(os.environ.get('WORLD_SIZE', 1)) > 1:
        num_workers = int(os.environ['WORLD_SIZE'])
        if 'RANK' not in os.environ:
            raise ValueError("RANK environment variable must be set when WORLD_SIZE > 1")
        worker_id = int(os.environ['RANK'])
    else:
        worker_id, num_workers = 0, 1

    if num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {num_workers}")
    if worker_id is None or not (0 <= worker_id < num_workers):
        raise ValueError(f"worker_id must be in [0, {num_workers}), got {worker_id}")

    if num_workers > 1 and args.output.suffix != IndexCheckpointFormat.suffix:
        raise ValueError("Multi-worker merge requires an .index output path (e.g. merged.ckpt.index)")

    if args.output.suffix == IndexCheckpointFormat.suffix:
        _merge_to_index(
            args.source,
            args.output,
            src_checkpointer=src_checkpointer,
            model_only=args.model_only,
            max_shard_size=max_shard_size,
            worker_id=worker_id,
            num_workers=num_workers,
        )
    else:
        if args.max_shard_size is not None:
            logger.warning("--max-shard-size is ignored for non-.index output: %s", args.output)
        files = _list_rank_files(args.source, src_checkpointer)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        merged = Trainer._merge_checkpoint(files, model_only=args.model_only, checkpointer=src_checkpointer)
        _validate_runtime_ngpus(args.source, len(files), merged)
        Checkpointer().save(merged, args.output)


if __name__ == '__main__':
    argv = sys.argv[1:]
    if len(argv) == 0:
        raise ValueError("Expected `merge` or `distribute`")
    if argv[0] == 'merge':
        _merge_checkpoint(argv[1:])
    elif argv[0] == 'distribute':
        if len(argv) < 5:
            raise ValueError("Not enough arguments. Expected at least `distribute <from> <to> -f <trainer args yml> <optional other trainer args>`")
        from_ = argv[1]
        to_ = argv[2]
        train_args = TrainerArgs.from_cli(argv[3:])
        # never broadcast generated files.
        train_args.broadcast_strategy = 'none'
        train_args.checkpoint.resume_from = None
        # Offline rank simulation cannot run cross-rank initialization checks.
        train_args.debug.param_init_check = False
        _distribute_checkpoint(train_args, from_, to_)
    else:
        raise ValueError(f"Unknown command: {argv[0]}")
else:
    # we have patched too many things.
    # please run this script with `python -m nnscaler.cli.checkpoint`
    raise ImportError("checkpoint.py should be run as a script.")
