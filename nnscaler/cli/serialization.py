#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from __future__ import annotations

from typing import Any, Callable, Protocol, Type
from pathlib import Path
from functools import partial
import json
import math
import shutil
import time
import logging
import re

import torch

from nnscaler.runtime.checkpoint import LazyTensor
from nnscaler.runtime.serialization import _torch_load_supports_mmap, load, save, torch_load, torch_save
from nnscaler.utils import transform_recursively


logger = logging.getLogger(__name__)
DEFAULT_MAX_SHARD_SIZE = '4GB'


class _LoadProc(Protocol):
    def __call__(self, f: str | Path, *, device='cpu') -> Any: ...


class _SaveProc(Protocol):
    def __call__(self, obj: Any, f: str | Path) -> None: ...


class CheckpointFormat(Protocol):
    """
    A placeholder class for new serialization formats.
    """
    name: str
    suffix: str

    @classmethod
    def load(cls, f: str | Path, *, device='cpu') -> Any:
        ...

    @classmethod
    def save(cls, obj: Any, f: str | Path) -> None:
        ...


class SerializationRunner(Protocol):
    name: str

    def run_load(
        self,
        load_func: _LoadProc,
        f: str | Path,
        *,
        device='cpu'
    ) -> Any:
        ...

    def run_save(
        self,
        save_func: _SaveProc,
        obj: Any,
        f: str | Path
    ) -> None:
        ...

    def flush(self) -> None:
        """
        Flushes any pending operations for saving.
        Loading operations are assumed to be synchronous.
        """
        ...


class _DefaultSerializationRunner:
    name: str = ''

    def __init__(self, *, mmap_load: bool | None = None):
        # Checkpointer passes this setting to the torch callback.
        self.mmap_load = mmap_load

    def run_load(
        self,
        load_func: _LoadProc,
        f: str | Path,
        *,
        device='cpu'
    ) -> Any:
        return load_func(f, device=device)

    def run_save(
        self,
        save_func: _SaveProc,
        obj: Any,
        f: str | Path
    ) -> None:
        save_func(obj, f)

    def flush(self) -> None:
        pass


def make_hybrid_serialization_runner(
    load_serializer: Type[SerializationRunner],
    save_serializer: Type[SerializationRunner]
) -> Type[SerializationRunner]:
    """
    Creates a hybrid serialization runner that uses different runners for loading and saving.
    """
    class HybridSerializationRunner(SerializationRunner):
        name = f"{load_serializer.name}:{save_serializer.name}"

        def __init__(self, load_args=None, save_args=None):
            self._load_runner = load_serializer(**(load_args or {}))
            self._save_runner = save_serializer(**(save_args or {}))

        def run_load(
            self,
            load_func: _LoadProc,
            f: str | Path,
            *,
            device='cpu'
        ) -> Any:
            return self._load_runner.run_load(load_func, f, device=device)

        def run_save(
            self,
            save_func: _SaveProc,
            obj: Any,
            f: str | Path
        ) -> None:
            self._save_runner.run_save(save_func, obj, f)

        def flush(self) -> None:
            self._save_runner.flush()

    return HybridSerializationRunner


def _torch_load(f: str | Path, *, device='cpu', mmap=None) -> Any:
    # An omitted flag keeps the runtime's format-aware default. Older PyTorch
    # versions always read eagerly and do not accept the mmap keyword.
    options = {} if mmap is None or not _torch_load_supports_mmap(torch.__version__) else {'mmap': mmap}
    return torch_load(f, map_location=device, weights_only=False, **options)


def _torch_save(obj: Any, f: str | Path) -> None:
    torch_save(obj, f)


class IndexCheckpointFormat:
    """
    Sharded JSON index format (`*.<registered_suffix>.index`) wrapping any registered checkpoint format.
    The index file lists per-section shard files (`{stem}.{section}.{i:05d}{inner_suffix}`) stored
    alongside it and dynamically resolves the shard format's load/save handlers from `Checkpointer`.

    Example layout for `merged.ckpt.index`:
        merged.ckpt.index
        merged.model.00000.ckpt
        merged.model.00001.ckpt
        merged.optimizer.00000.ckpt
        merged.optimizer.00001.ckpt
        merged.metadata.00000.ckpt

    Example JSON content of `merged.ckpt.index`:
        {
          "model": [
            "merged.model.00000.ckpt",
            "merged.model.00001.ckpt"
          ],
          "optimizer": [
            "merged.optimizer.00000.ckpt",
            "merged.optimizer.00001.ckpt"
          ],
          "metadata": [
            "merged.metadata.00000.ckpt"
          ]
        }

    Note:
        Parent directories are created automatically when saving. Saving to a fresh directory
        is recommended, as overwriting an existing path does not remove unreferenced old shard files.
    """
    suffix: str = '.index'
    _SIZE_UNITS: dict[str, int] = {
        '': 1 << 20,
        'm': 1 << 20, 'mb': 1 << 20, 'mib': 1 << 20,
        'g': 1 << 30, 'gb': 1 << 30, 'gib': 1 << 30,
    }

    @classmethod
    def parse_size(cls, spec: int | float | str) -> int:
        """
        Parse a shard size specification into bytes.
        Numeric values and unitless strings default to binary MB (1024**2 bytes);
        supported units are MB/MiB/M (1024**2) and GB/GiB/G (1024**3).
        """
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            size = int(spec * (1 << 20))
        else:
            if not isinstance(spec, str):
                raise TypeError(f"Invalid size specification: {spec!r}")
            match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([a-zA-Z]*)', spec.strip())
            if not match:
                raise ValueError(f"Invalid size specification: {spec!r}")
            num, unit = float(match.group(1)), match.group(2).lower()
            if unit not in cls._SIZE_UNITS:
                raise ValueError(f"Unknown size unit in {spec!r}")
            size = int(num * cls._SIZE_UNITS[unit])

        if size <= 0:
            raise ValueError(f"Size must be positive, got {spec!r}")
        return size

    @classmethod
    def resolve_part_handlers(cls, path: Path) -> tuple[_LoadProc, _SaveProc]:
        if path.suffix != cls.suffix:
            raise ValueError(f"Expected {cls.suffix} suffix: {path}")
        inner = path.with_suffix('').suffix
        if inner not in Checkpointer.SUFFIX_MAP or inner == cls.suffix:
            raise ValueError(f"Expected a registered shard suffix before {cls.suffix}: {path}")
        return Checkpointer.SUFFIX_HANDLERS.get(inner, (_torch_load, _torch_save))

    @classmethod
    def tensor_bytes(cls, value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, LazyTensor):
            return math.prod(value.shape) * torch.empty((), dtype=value.dtype).element_size()
        if isinstance(value, dict):
            return sum(cls.tensor_bytes(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(cls.tensor_bytes(v) for v in value)
        return 0

    @staticmethod
    def _materialize(value: Any) -> Any:
        cache: dict[int, torch.Tensor] = {}

        def _to_tensor(v: Any) -> torch.Tensor:
            vid = id(v)
            if vid in cache:
                return cache[vid]
            if isinstance(v, LazyTensor):
                t = v.materialize()
            elif v.is_contiguous() and v.untyped_storage().nbytes() > v.numel() * v.element_size():
                # Avoid serializing an entire reducer bucket backing a small tensor view.
                t = v.clone()
            else:
                t = v.contiguous()
            cache[vid] = t
            return t

        return transform_recursively(value, _to_tensor, (torch.Tensor, LazyTensor))

    @classmethod
    def _split_dict(cls, data: dict, max_shard_size: int) -> list[tuple[dict, int]]:
        """
        Split a dict into shards under `max_shard_size` by top-level keys.
        Nested structures (e.g., per-parameter optimizer state dicts) are kept intact
        with their tensor bytes summed recursively; top-level keys aliasing the same
        object are grouped into the same shard.
        """
        groups: list[tuple[list[Any], int]] = []
        by_value_id: dict[int, int] = {}
        for key, value in data.items():
            vid = id(value)
            if vid in by_value_id:
                groups[by_value_id[vid]][0].append(key)
                continue
            by_value_id[vid] = len(groups)
            groups.append(([key], cls.tensor_bytes(value)))

        shards: list[tuple[dict, int]] = []
        part: dict = {}
        size = 0
        for keys, nbytes in groups:
            if size and size + nbytes > max_shard_size:
                shards.append((part, size))
                part = {}
                size = 0
            for key in keys:
                part[key] = data[key]
            size += nbytes
        if part:
            shards.append((part, size))
        return shards

    @classmethod
    def plan_shards(
        cls, obj: dict, path: Path, max_shard_size: int, *, shard_token: str | None = None,
    ) -> tuple[dict[str, list[str]], list[tuple[Path, dict, int, bool]]]:
        """Plan index JSON metadata and per-shard `(file_path, shard_dict, est_bytes, materialize_required)` tasks."""
        if max_shard_size <= 0:
            raise ValueError("max_shard_size must be positive")
        if not isinstance(obj, dict):
            raise TypeError("An indexed checkpoint must be a dictionary")

        inner_path = path.with_suffix('')
        stem, inner_suffix = inner_path.stem, inner_path.suffix
        prefix = f'{stem}.{shard_token}' if shard_token else stem
        # shard model and optimizer.state.
        # all other states go into the metadata section.
        metadata = dict(obj)
        sections: dict[str, dict] = {}
        if isinstance(metadata.get('model'), dict):
            sections['model'] = metadata.pop('model')
        optimizer = metadata.get('optimizer')
        if isinstance(optimizer, dict) and isinstance(optimizer.get('state'), dict):
            metadata['optimizer'] = dict(optimizer)
            sections['optimizer'] = metadata['optimizer'].pop('state')
        sections['metadata'] = metadata

        index: dict[str, list[str]] = {}
        tasks: list[tuple[Path, dict, int, bool]] = []
        for section, data in sections.items():
            if section == 'metadata':
                # Metadata (e.g. dataloader state) can be deeply nested; save it as one file
                # without recursively walking it for tensor sizing, materialization, or eviction.
                if data:
                    shard_path = path.with_name(f'{prefix}.metadata.00000{inner_suffix}')
                    index[section] = [shard_path.name]
                    tasks.append((shard_path, data, 0, False))
                else:
                    index[section] = []
                continue
            index[section] = []
            for i, (part, est_bytes) in enumerate(cls._split_dict(data, max_shard_size)):
                shard_path = path.with_name(f'{prefix}.{section}.{i:05d}{inner_suffix}')
                index[section].append(shard_path.name)
                tasks.append((shard_path, part, est_bytes, True))
        return index, tasks

    @classmethod
    def save_shard(
        cls, part: dict, shard_path: Path, save_func: _SaveProc, *, materialize_required: bool = True,
    ) -> None:
        """
        Save a single shard to disk.

        Args:
            part (dict): The shard data to save.
            shard_path (Path): The path to save the shard to.
            save_func (_SaveProc): The function to use for saving the shard.
            materialize_required (bool, optional): Whether the shard needs to be materialized before saving. Defaults to True.
        """
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        save_func(cls._materialize(part) if materialize_required else part, shard_path)

    @staticmethod
    def write_index(path: Path, index: dict[str, list[str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(index, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, f: str | Path, *, device='cpu') -> dict:
        path = Path(f)
        load_part, _ = cls.resolve_part_handlers(path)
        inner_suffix = path.with_suffix('').suffix
        index = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(index, dict) or 'metadata' not in index or index.keys() - {'model', 'optimizer', 'metadata'}:
            raise ValueError(f"Invalid checkpoint index: {path}")

        sections: dict[str, dict] = {}
        for section, files in index.items():
            if not isinstance(files, list):
                raise ValueError(f"Expected a file list for {section} in {path}")
            result = sections[section] = {}
            for name in files:
                # name should be a file in the same directory (no dir part),
                # and should end with the inner suffix (so we can use the correct `load`)
                if not isinstance(name, str) or Path(name).name != name or not name.endswith(inner_suffix):
                    raise ValueError(f"Invalid shard name {name!r} in {path}")
                part = load_part(path.with_name(name), device=device)
                if not isinstance(part, dict) or result.keys() & part.keys():
                    raise ValueError(f"Invalid or duplicate {section} entries in {name}")
                result.update(part)

        state = sections['metadata']
        if 'model' in sections:
            state['model'] = sections['model']
        if 'optimizer' in sections:
            if not isinstance(state.get('optimizer'), dict):
                raise ValueError(f"Missing optimizer metadata in {path}")
            state['optimizer']['state'] = sections['optimizer']
        return state

    @classmethod
    def save(cls, obj: Any, f: str | Path, *, max_shard_size: int | float | str = DEFAULT_MAX_SHARD_SIZE) -> None:
        path = Path(f)
        _, save_part = cls.resolve_part_handlers(path)
        limit = cls.parse_size(max_shard_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        index, tasks = cls.plan_shards(obj, path, limit)
        # Invalidate any pre-existing index before overwriting shards so a mid-save failure
        # cannot leave an old index pointing to a mix of old and new shards.
        path.unlink(missing_ok=True)
        for shard_path, part, est_bytes, materialize_required in tasks:
            if est_bytes > limit:
                logger.warning(
                    "Checkpoint shard %s is %d bytes, exceeding max_shard_size=%d bytes.",
                    shard_path, est_bytes, limit,
                )
            cls.save_shard(part, shard_path, save_part, materialize_required=materialize_required)
        cls.write_index(path, index)


class Checkpointer:
    # the format of the checkpoint file
    # keys: epoch, step, rank
    # currently it is not configurable
    # TODO: make it configurable
    CHECKPOINT_FILE_NAME_FORMAT: str = '{rank}{suffix}'
    CHECKPOINT_FILE_FORMAT: str = '{epoch:04d}-{step:04d}/' + CHECKPOINT_FILE_NAME_FORMAT
    _CHECKPOINT_DIR_PATTERN = re.compile(r'(?:epoch)?([0-9]+)-(?:step)?([0-9]+)')
    CHECKPOINT_LAST_DIR_NAME: str = 'last'
    CHECKPOINT_BEST_DIR_NAME: str = 'best'
    CHECKPOINT_MERGED_FILE_NAME: str = 'merged{suffix}'
    CHECKPOINT_LAST_FILE_FORMAT: str = 'last/{rank}{suffix}'
    CHECKPOINT_BEST_FILE_FORMAT: str = 'best/{rank}{suffix}'
    # Suffixes are registered in two distinct tables:
    # 1. `NAME_MAP` / `SUFFIX_MAP`: standalone per-rank checkpoint formats (e.g. `.ckpt`, `.safetensors`).
    #    Used for format selection, rank file naming/listing (`*_for_rank`, `list_checkpoints`), and `convert_format`.
    # 2. `SUFFIX_HANDLERS`: low-level load/save dispatch by file suffix for explicit paths in `load()` / `save()`.
    #    Entries only in `SUFFIX_HANDLERS` (such as `.index` for sharded merged checkpoints) are not
    #    per-rank formats and cannot be selected via `Checkpointer(format=...)` or `convert_format`.
    NAME_MAP: dict[str, str] = {
        'pt': '.ckpt',
        'safetensors': '.safetensors'
    }
    SUFFIX_MAP: dict[str, str] = {v: k for k, v in NAME_MAP.items()}
    # will use torch.load and torch.save for other suffixes
    SUFFIX_HANDLERS: dict[str, tuple[_LoadProc, _SaveProc]] = {
        '.safetensors': (load, save),
        # load/save only suffix
        IndexCheckpointFormat.suffix: (IndexCheckpointFormat.load, IndexCheckpointFormat.save),
    }
    REGISTERED_RUNNERS: dict[str, Type[SerializationRunner]] = {
        '': _DefaultSerializationRunner,
    }

    def __init__(self, format: str = 'pt', serializer: str = None, serializer_args: dict[str, Any] = None):
        """
        Args:
            format (`str`, *optional*, defaults to `"pt"`):
                The checkpoint format to use. Builtin formats are:
                - `"pt"`: PyTorch checkpoint format.
                - `"safetensors"`: Safetensors format.
            serializer (`str`, *optional*):
                The serialization runner to use. Builtin runners are:
                - `""` (empty string): Default runner that directly uses the load and save functions.
                You can also specify a hybrid runner by using the format `load_serializer:save_serializer`,
                e.g., `"split:async"`.
            serializer_args (`dict`, *optional*):
                args for the serialization runner. If a runner explicitly opts
                out via `mmap_load=False`, the PyTorch callback it receives
                also reads eagerly. For a hybrid runner this belongs in `load_args`.
        """
        if format not in self.NAME_MAP:
            raise ValueError(f"Unsupported checkpoint format: {format}")
        self.format = format
        self.suffix = self.NAME_MAP[format]

        self.runner: SerializationRunner
        serializer = serializer or ''

        load_args = serializer_args or {}
        if ':' in serializer:
            load_args = load_args.get('load_args') or {}
            parts = serializer.split(':')
            if len(parts) != 2:
                raise ValueError(f"Invalid hybrid serialization runner: {serializer}")
            load_serializer_name = parts[0]
            save_serializer_name = parts[1]
            if load_serializer_name not in self.REGISTERED_RUNNERS:
                raise ValueError(f"Unsupported serialization runner: {load_serializer_name}")
            if save_serializer_name not in self.REGISTERED_RUNNERS:
                raise ValueError(f"Unsupported serialization runner: {save_serializer_name}")
            load_serializer_type = self.REGISTERED_RUNNERS[load_serializer_name]
            save_serializer_type = self.REGISTERED_RUNNERS[save_serializer_name]
            runner_cls = make_hybrid_serialization_runner(
                load_serializer_type,
                save_serializer_type
            )
        else:
            if serializer not in self.REGISTERED_RUNNERS:
                raise ValueError(f"Unsupported serialization runner: {serializer}")
            runner_cls = self.REGISTERED_RUNNERS[serializer]

        self.runner = runner_cls(**(serializer_args or {}))
        # A split runner can delegate all three payloads to this callback
        # when mmap is disabled. Do not re-enable it inside torch_load.
        self._disable_mmap = load_args.get('mmap_load') is False

    def get_checkpoint_file_path(self, epoch: int, step: int, rank: int) -> str:
        return self.CHECKPOINT_FILE_FORMAT.format(epoch=epoch, step=step, rank=rank, suffix=self.suffix)

    def get_last_checkpoint_file_path(self, rank: int) -> str:
        return self.CHECKPOINT_LAST_FILE_FORMAT.format(rank=rank, suffix=self.suffix)

    def get_best_checkpoint_file_path(self, rank: int) -> str:
        return self.CHECKPOINT_BEST_FILE_FORMAT.format(rank=rank, suffix=self.suffix)

    def get_merged_checkpoint_file_name(self) -> str:
        return self.CHECKPOINT_MERGED_FILE_NAME.format(suffix=self.suffix)

    def get_last_dir_name(self) -> str:
        return self.CHECKPOINT_LAST_DIR_NAME

    def get_best_dir_name(self) -> str:
        return self.CHECKPOINT_BEST_DIR_NAME

    @classmethod
    def find_latest_checkpoint(cls, directory: str | Path) -> str | None:
        """Return the newest numbered checkpoint directory (epoch, step), or None.

        In distributed training rank zero lists the directory once and broadcasts
        the chosen name or scan error. The caller validates its contents on load.
        """
        directory = Path(directory)

        def newest_name():
            if not directory.exists():
                return None
            candidates = []
            for path in directory.iterdir():
                match = cls._CHECKPOINT_DIR_PATTERN.fullmatch(path.name)
                if match and path.is_dir():
                    candidates.append((int(match[1]), int(match[2]), path.name))
            return max(candidates)[2] if candidates else None

        dist = torch.distributed
        if dist.is_available() and dist.is_initialized():
            reply = [None]
            if dist.get_rank() == 0:
                try:
                    reply[0] = (newest_name(), None)
                except Exception as exc:
                    reply[0] = (None, f'{type(exc).__name__}: {exc}')
            dist.broadcast_object_list(reply, src=0)
            name, error = reply[0]
            if error is not None:
                raise RuntimeError(f'Checkpoint discovery failed on rank zero: {error}')
        else:
            name = newest_name()
        return str(directory / name) if name is not None else None

    def load(self, f: str | Path, *, device='cpu') -> Any:
        """
        Loads a checkpoint file

        Args:
            f: filename of the checkpoint file.
               if the suffix is .safetensors, it will be loaded as safetensors file.
               otherwise, it will be loaded as a PyTorch checkpoint file.
            device (`str`, *optional*, defaults to `"cpu"`):
                The device on which you want the tensors.
        """
        suffix = Path(f).suffix
        if suffix in self.SUFFIX_HANDLERS:
            load_func, _ = self.SUFFIX_HANDLERS[suffix]
            if suffix not in self.SUFFIX_MAP:
                # Suffixes only in SUFFIX_HANDLERS (e.g. `.index`) are self-contained formats
                # that bypass per-rank serialization runners.
                return load_func(f, device=device)
        else:
            load_func = partial(_torch_load, mmap=False) if self._disable_mmap else _torch_load

        return self.runner.run_load(load_func, f, device=device)

    def save(self, obj: Any, f: str | Path) -> None:
        """
        Saves a checkpoint file

        Args:
            obj (`Any`):
                The object to save.
            f: filename of the checkpoint file.
               if the suffix is .safetensors, it will be saved as safetensors file.
               otherwise, it will be saved as a PyTorch checkpoint file.
        """
        suffix = Path(f).suffix
        if suffix in self.SUFFIX_HANDLERS:
            _, save_func = self.SUFFIX_HANDLERS[suffix]
            if suffix not in self.SUFFIX_MAP:
                # Suffixes only in SUFFIX_HANDLERS (e.g. `.index`) are self-contained formats
                # that bypass per-rank serialization runners.
                save_func(obj, f)
                return
        else:
            save_func = _torch_save

        self.runner.run_save(save_func, obj, f)

    def load_for_rank(self, dir: str | Path, rank: int, device='cpu') -> Any:
        """
        Loads a checkpoint file for a specific rank

        Args:
            dir (`str`):
                The directory where the checkpoint files are stored.
            rank (`int`):
                The rank of the checkpoint file to load.
            device (`str`, `int`, *optional*):
                The device on which you want the tensors.
        """
        for suffix in self.NAME_MAP.values():
            f = Path(dir) / f"{rank}{suffix}"
            if f.exists():
                return self.load(f, device=device)
        raise FileNotFoundError(f"No checkpoint file found for rank {rank} in directory {dir}")

    def save_for_rank(self, obj: Any, dir: str | Path, rank: int) -> None:
        """
        Saves a checkpoint file for a specific rank

        Args:
            obj (`Any`):
                The object to save.
            dir (`str`):
                The directory where the checkpoint files are stored.
            rank (`int`):
                The rank of the checkpoint file to save.
        """
        f = Path(dir) / self.CHECKPOINT_FILE_NAME_FORMAT.format(rank=rank, suffix=self.suffix)
        self.save(obj, f)

    def remove_for_rank(self, dir: str | Path, rank: int) -> None:
        """
        Removes a checkpoint file for a specific rank.
        Args:
            dir (`str`):
                The directory where the checkpoint files are stored.
            rank (`int`):
                The rank of the checkpoint file to remove.
        """
        suffixes = set(list(self.NAME_MAP.values()) + [self.suffix])
        for suffix in suffixes:
            f = Path(dir) / f"{rank}{suffix}"
            f.unlink(missing_ok=True)
            for extra_file in Path(dir).glob(f"{rank}{suffix}.*"):
                extra_file.unlink(missing_ok=True)

    def copy_for_rank(self, src: str | Path, dst: str | Path, rank: int, symlink: bool = False) -> None:
        """
        Copies a checkpoint file for a specific rank from one directory to another.
        Args:
            src (`str`):
                The source directory where the checkpoint files are stored.
            dst (`str`):
                The destination directory where the checkpoint files will be copied.
            rank (`int`):
                The rank of the checkpoint file to copy.
            symlink (`bool`, *optional*, defaults to `False`):
                Whether to create a symbolic link instead of copying the file.
        """
        self.remove_for_rank(dst, rank)

        src = Path(src).resolve()
        dst = Path(dst).resolve()
        dst.mkdir(parents=True, exist_ok=True)

        src_f = Path(src) / f"{rank}{self.suffix}"
        dst_f = Path(dst) / f"{rank}{self.suffix}"

        if not src_f.exists():
            raise FileNotFoundError(f"No checkpoint file found for rank {rank} in directory {src}")

        if symlink:
            # this restricts symlink creation within the same directory
            # so we can create relative symlink safely
            if src.parent != dst.parent:
                raise ValueError("Cannot create symlink when source and destination are not in the same directory.")

        if symlink:
            self._create_symlink_with_retry(Path('..') / src.name / src_f.name, dst_f)
            for extra_file in src.glob(f"{rank}{self.suffix}.*"):
                dst_extra_file = Path(dst) / extra_file.name
                self._create_symlink_with_retry(Path('..') / src.name / extra_file.name, dst_extra_file)
        else:
            shutil.copy2(src_f, dst_f)
            for extra_file in src.glob(f"{rank}{self.suffix}.*"):
                dst_extra_file = Path(dst) / extra_file.name
                shutil.copy2(extra_file, dst_extra_file)

    @classmethod
    def _create_symlink_with_retry(cls, src: str | Path, dst: str | Path) -> None:
        dst = Path(dst)
        dst.unlink(missing_ok=True)

        # deletion in blobfuse is not immediate sometimes
        # so we retry until success
        while True:
            try:
                dst.symlink_to(Path(src))
                break
            except FileExistsError:
                logger.warning(f"Creating symlink {dst} failed. Retrying...")
                dst.unlink(missing_ok=True)
                time.sleep(0.1)

        logger.info(f"Symlink {dst} created.")

    def list_checkpoints(self, dir: str | Path) -> list[Path]:
        """
        List the main checkpoint files in a directory
        Args:
            dir (`str`):
                The directory where the checkpoint files are stored.
        Returns:
            (`list[Path]`):
                The list of checkpoint files in the directory.
        """
        p = Path(dir)
        files = []
        for suffix in self.NAME_MAP.values():
            fs = list(p.glob(f"*{suffix}"))
            if fs:
                if files:
                    raise ValueError(f"Mixed checkpoint file formats in directory {dir}")
                else:
                    files.extend(fs)
        return files

    def flush(self) -> None:
        """
        Flushes any pending operations.
        """
        self.runner.flush()

    @classmethod
    def get_format(cls, suffix: str) -> str:
        """
        Gets the format name from the suffix.
        """
        suffix = '.' + suffix.lstrip('.')
        if suffix not in Checkpointer.SUFFIX_MAP:
            raise ValueError(f"Unsupported checkpoint suffix: {suffix}")
        return Checkpointer.SUFFIX_MAP[suffix]


def register_format(format: Type[CheckpointFormat]) -> None:
    """
    Registers a new serialization format.
    """
    suffix = '.' + format.suffix.lstrip('.')
    Checkpointer.NAME_MAP[format.name] = suffix
    Checkpointer.SUFFIX_MAP[suffix] = format.name
    Checkpointer.SUFFIX_HANDLERS[suffix] = (format.load, format.save)


def register_serialization_runner(runner: Type[SerializationRunner]) -> None:
    """
    Register a new serialization runner, which can intercept the load and save process.
    For example, file redirection, chunking, asynchronous IO or other logic.

    Please note if you create extra files during saving,
    you must make sure
    1. the suffix of the main checkpoint file must match registered formats.
    2. the name of extra files should start with the main checkpoint file name + '.',
        but the suffix should not conflict with registered formats.

    For example, if the input checkpoint file is `model.ckpt`,
    you must create a file called 'model.ckpt',
    and you can use extra file names like 'model.ckpt.1', 'model.ckpt.meta', 'model.ckpt.opt' etc.
    """
    if ':' in runner.name:
        raise ValueError("Serialization runner name cannot contain ':'")
    Checkpointer.REGISTERED_RUNNERS[runner.name] = runner


def convert_format(
    src: str | Path,
    dst: str | Path,
    *,
    src_serializer: str = None,
    src_serializer_args: dict = None,
    dst_serializer: str = None,
    dst_serializer_args: dict = None,
    device: str = 'cpu'
) -> None:
    """
    Converts a checkpoint file from one format to another.
    Only formats whose suffixes are registered in `Checkpointer.NAME_MAP` are supported.

    Args:
        src (`str` or `Path`):
            The input checkpoint file.
        dst (`str` or `Path`):
            The output checkpoint file.
        src_serializer (`str`, *optional*):
            The serialization runner of the input checkpoint file.
        src_serializer_args (`dict`, *optional*):
            The arguments for the serialization runner of the input checkpoint file.
        dst_serializer (`str`, *optional*):
            The serialization runner of the output checkpoint file.
        dst_serializer_args (`dict`, *optional*):
            The arguments for the serialization runner of the output checkpoint file.
        device (`str`, *optional*, defaults to `"cpu"`):
            The device on which you want the tensors.
    """
    src_format = Checkpointer.get_format(Path(src).suffix)
    dst_format = Checkpointer.get_format(Path(dst).suffix)

    if src_format == dst_format and src_serializer == dst_serializer:
        raise ValueError("Input and output formats and serializers are the same, no conversion needed.")

    src_checkpointer = Checkpointer(format=src_format, serializer=src_serializer, serializer_args=src_serializer_args)
    dst_checkpointer = Checkpointer(format=dst_format, serializer=dst_serializer, serializer_args=dst_serializer_args)

    obj = src_checkpointer.load(src, device=device)
    dst_checkpointer.save(obj, dst)
    dst_checkpointer.flush()
