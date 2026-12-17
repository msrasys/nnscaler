#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Multi-rank in-process collective training parity tests for YOCO (CP, CPxTP, CPxEP, TP, ETP, PPxCP).

Runs real generated ``GenModel._train_step`` + ``wreducer.sync_grads()`` + multi-step ``AdamW``
across 4 concurrent worker threads on a 0-GPU CPU machine (using pure-Python thread barriers and
``queue.Queue`` P2P mailboxes with zero ``/dev/shm`` dependency), asserting exact loss, merged
gradient, and updated-weight parity against single-GPU ``YOCOForCausalLM``.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from pathlib import Path
import queue
import sys
import threading
from typing import Any
import importlib.util

import pytest
import torch
import torch.distributed as dist

import nnscaler
import nnscaler.flags
import nnscaler.runtime.adapter.collectives
import nnscaler.runtime.adapter.reducer
import nnscaler.runtime.device
import nnscaler.runtime.executor
import nnscaler.runtime.module
from examples.YOCO.compile import compile_yoco, load_strategy_config
from examples.YOCO.configs.model_configs import build_dummy_samples
from examples.YOCO.rewrites.model_rewrites import YOCOCausalLMTaskWrapper


class _CompletedWork:
    def __init__(self, fn=None):
        self._fn = fn
        self._done = False

    def wait(self, timeout=None):
        if not self._done and self._fn is not None:
            self._fn()
        self._done = True
        return True

    def is_completed(self):
        return True


class _InMemoryProcessGroup:
    """Thread-synchronized process group over an explicit tuple of global ranks."""

    def __init__(self, ranks: tuple[int, ...], world: "_InProcessDistWorld"):
        self.ranks = tuple(ranks)
        self.world = world
        self._barrier = threading.Barrier(len(self.ranks))
        self._lock = threading.Lock()
        self._slots: list[Any] = [None] * len(self.ranks)

    def local_rank(self, global_rank: int) -> int:
        return self.ranks.index(global_rank)

    def exchange(self, global_rank: int, payload: Any) -> list[Any]:
        idx = self.local_rank(global_rank)
        self._slots[idx] = payload
        self._barrier.wait()
        gathered = list(self._slots)
        self._barrier.wait()
        if idx == 0:
            for i in range(len(self._slots)):
                self._slots[i] = None
        self._barrier.wait()
        return gathered


class _ThreadLocalDict(dict):
    """Thread-local dict wrapper isolating Executor segment state per rank thread."""

    def __init__(self):
        super().__init__()
        self._tls = threading.local()

    def _d(self) -> dict:
        d = getattr(self._tls, "data", None)
        if d is None:
            d = {}
            self._tls.data = d
        return d

    def __getitem__(self, key):
        return self._d()[key]

    def __setitem__(self, key, value):
        self._d()[key] = value

    def __delitem__(self, key):
        del self._d()[key]

    def __contains__(self, key):
        return key in self._d()

    def get(self, key, default=None):
        return self._d().get(key, default)

    def pop(self, key, *args):
        return self._d().pop(key, *args)

    def setdefault(self, key, default=None):
        return self._d().setdefault(key, default)

    def clear(self):
        self._d().clear()

    def keys(self):
        return self._d().keys()

    def values(self):
        return self._d().values()

    def items(self):
        return self._d().items()

    def __len__(self):
        return len(self._d())


class _ThreadLocalRuntimeFlag:
    """Thread-local RuntimeFlag proxy so pipeline stages do not race on skip_reducer."""

    def __init__(self, orig_cls):
        object.__setattr__(self, "_orig_cls", orig_cls)
        object.__setattr__(self, "_tls", threading.local())

    def __getattr__(self, name: str):
        d = self._tls.__dict__
        if name in d:
            return d[name]
        return getattr(self._orig_cls, name)

    def __setattr__(self, name: str, value: Any):
        self._tls.__dict__[name] = value


class _MockDeviceGroup:
    """Per-rank thread-local DeviceGroup matching nnscaler.runtime.device._DeviceGroup."""

    def __init__(self, rank: int, world: "_InProcessDistWorld"):
        self.rank = rank
        self.world_size = world.world_size
        self.local_world_size = world.world_size
        self.local_rank = rank
        self.node_rank = 0
        self._world = world
        self.groups: dict[str, Any] = {"1" * self.world_size: None}
        self.streams: dict[str, Any] = {"default": None}
        self.events: dict[str, Any] = {}

    def bitmap(self, ranks) -> str:
        bits = ["0"] * self.world_size
        for r in ranks:
            bits[r] = "1"
        return "".join(bits)

    def group_exists(self, ranks) -> bool:
        return self.bitmap(ranks) in self.groups

    def get_group(self, ranks):
        if len(ranks) == self.world_size:
            return None
        bits = self.bitmap(ranks)
        if bits not in self.groups:
            sorted_ranks = tuple(i for i, b in enumerate(bits) if b == "1")
            self.groups[bits] = self._world.get_or_create_pg(sorted_ranks)
        return self.groups[bits]

    def get_groups(self, groups_list):
        return [self.get_group(g) for g in groups_list]

    def get_p2p_group(self, src: int, dst: int):
        return self.get_group([src, dst])

    def get_stream(self, name: str = "default"):
        return None


class _InProcessDistWorld:
    """Thread-based torch.distributed backend supporting collectives and P2P."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.tls = threading.local()
        self._pg_lock = threading.Lock()
        self._pgs: dict[tuple[int, ...], _InMemoryProcessGroup] = {
            tuple(range(world_size)): _InMemoryProcessGroup(tuple(range(world_size)), self)
        }
        self._mailboxes: dict[tuple[int, int], queue.Queue] = {
            (s, d): queue.Queue()
            for s in range(world_size)
            for d in range(world_size)
            if s != d
        }
        self._device_groups = [_MockDeviceGroup(r, self) for r in range(world_size)]
        self._async_handlers = [nnscaler.runtime.executor._AsyncCommHandler() for r in range(world_size)]

    @property
    def current_rank(self) -> int:
        return getattr(self.tls, "rank", 0)

    def get_or_create_pg(self, ranks: tuple[int, ...]) -> _InMemoryProcessGroup:
        key = tuple(ranks)
        with self._pg_lock:
            if key not in self._pgs:
                self._pgs[key] = _InMemoryProcessGroup(key, self)
            return self._pgs[key]

    def _resolve_pg(self, group) -> _InMemoryProcessGroup:
        if group is None or group is dist.group.WORLD:
            return self._pgs[tuple(range(self.world_size))]
        return group

    def run_ranks(self, fn):
        results = [None] * self.world_size
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def _worker(r: int):
            self.tls.rank = r
            try:
                results[r] = fn(r)
            except BaseException as exc:  # pragma: no cover - surfaced in main thread
                with err_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(self.world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120.0)
            if t.is_alive():
                raise TimeoutError(f"Worker thread timed out in {self.world_size}-rank collective test")
        if errors:
            raise errors[0]
        return results


@contextmanager
def _in_process_dist_context(monkeypatch, world_size: int):
    world = _InProcessDistWorld(world_size)

    world_pg = world.get_or_create_pg(tuple(range(world_size)))

    class _MockGroupNamespace:
        WORLD = world_pg
        NON_GROUP_MEMBER = getattr(dist.group, "NON_GROUP_MEMBER", object())

    monkeypatch.setattr(dist, "group", _MockGroupNamespace)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(
        dist,
        "get_rank",
        lambda group=None: world.current_rank
        if (group is None or group is dist.group.WORLD)
        else world._resolve_pg(group).local_rank(world.current_rank),
    )
    monkeypatch.setattr(
        dist,
        "get_world_size",
        lambda group=None: world_size
        if (group is None or group is dist.group.WORLD)
        else len(world._resolve_pg(group).ranks),
    )
    monkeypatch.setattr(
        dist,
        "get_process_group_ranks",
        lambda group=None: list(world._resolve_pg(group).ranks),
    )
    monkeypatch.setattr(
        dist,
        "get_global_rank",
        lambda group, group_rank: world._resolve_pg(group).ranks[group_rank],
    )
    monkeypatch.setattr(
        dist,
        "new_group",
        lambda ranks=None, timeout=None, backend=None, **kw: world.get_or_create_pg(
            tuple(range(world_size) if ranks is None else ranks)
        ),
    )
    monkeypatch.setattr(
        dist,
        "barrier",
        lambda group=None, async_op=False, **kw: (
            world._resolve_pg(group).exchange(world.current_rank, None),
            _CompletedWork() if async_op else None,
        )[1],
    )

    def _all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None, async_op: bool = False):
        pg = world._resolve_pg(group)
        gathered = pg.exchange(world.current_rank, tensor.detach().clone())
        stacked = torch.stack(gathered, dim=0)
        if op == dist.ReduceOp.SUM:
            reduced = stacked.sum(dim=0)
        elif hasattr(dist.ReduceOp, "AVG") and op == dist.ReduceOp.AVG:
            reduced = stacked.mean(dim=0)
        elif op == dist.ReduceOp.MAX:
            reduced = stacked.max(dim=0).values
        elif op == dist.ReduceOp.MIN:
            reduced = stacked.min(dim=0).values
        else:
            raise NotImplementedError(f"Unsupported ReduceOp: {op}")
        with torch.no_grad():
            tensor.copy_(reduced)
        return _CompletedWork() if async_op else None

    def _all_gather(tensor_list: list[torch.Tensor], tensor: torch.Tensor, group=None, async_op: bool = False):
        pg = world._resolve_pg(group)
        gathered = pg.exchange(world.current_rank, tensor.detach().clone())
        with torch.no_grad():
            for dst_t, src_t in zip(tensor_list, gathered):
                dst_t.copy_(src_t)
        return _CompletedWork() if async_op else None

    def _all_gather_into_tensor(output_tensor: torch.Tensor, input_tensor: torch.Tensor, group=None, async_op: bool = False):
        pg = world._resolve_pg(group)
        gathered = pg.exchange(world.current_rank, input_tensor.detach().clone())
        with torch.no_grad():
            output_tensor.copy_(torch.cat(gathered, dim=0).view_as(output_tensor))
        return _CompletedWork() if async_op else None

    def _reduce_scatter(output: torch.Tensor, input_list: list[torch.Tensor], op=dist.ReduceOp.SUM, group=None, async_op: bool = False):
        pg = world._resolve_pg(group)
        local_idx = pg.local_rank(world.current_rank)
        gathered = pg.exchange(world.current_rank, [t.detach().clone() for t in input_list])
        stacked = torch.stack([rank_inputs[local_idx] for rank_inputs in gathered], dim=0)
        reduced = stacked.sum(dim=0) if op == dist.ReduceOp.SUM else stacked.mean(dim=0)
        with torch.no_grad():
            output.copy_(reduced)
        return _CompletedWork() if async_op else None

    def _reduce_scatter_tensor(output: torch.Tensor, input_tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None, async_op: bool = False):
        pg = world._resolve_pg(group)
        chunks = list(input_tensor.chunk(len(pg.ranks), dim=0))
        return _reduce_scatter(output, chunks, op=op, group=group, async_op=async_op)

    def _all_to_all_single(
        output: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes=None,
        input_split_sizes=None,
        group=None,
        async_op: bool = False,
    ):
        pg = world._resolve_pg(group)
        n = len(pg.ranks)
        local_idx = pg.local_rank(world.current_rank)
        in_splits = list(input_split_sizes) if input_split_sizes is not None else [input_tensor.shape[0] // n] * n
        chunks = [c.detach().clone() for c in torch.split(input_tensor, in_splits, dim=0)]
        gathered = pg.exchange(world.current_rank, chunks)
        recv_chunks = [gathered[src_local][local_idx] for src_local in range(n)]
        with torch.no_grad():
            if output.numel() > 0:
                output.copy_(torch.cat(recv_chunks, dim=0))
        return _CompletedWork() if async_op else None

    def _send(tensor: torch.Tensor, dst: int, group=None, tag: int = 0):
        world._mailboxes[(world.current_rank, dst)].put(tensor.detach().clone())

    def _recv(tensor: torch.Tensor, src: int | None = None, group=None, tag: int = 0):
        assert src is not None
        payload = world._mailboxes[(src, world.current_rank)].get(timeout=60.0)
        with torch.no_grad():
            tensor.copy_(payload)
        return src

    def _isend(tensor: torch.Tensor, dst: int, group=None, tag: int = 0):
        _send(tensor, dst, group=group, tag=tag)
        return _CompletedWork()

    def _irecv(tensor: torch.Tensor, src: int | None = None, group=None, tag: int = 0):
        assert src is not None

        def _wait_recv():
            payload = world._mailboxes[(src, world.current_rank)].get(timeout=60.0)
            with torch.no_grad():
                tensor.copy_(payload)

        return _CompletedWork(_wait_recv)

    class _MockP2POp:
        def __init__(self, op, tensor: torch.Tensor, peer: int, group=None, tag: int = 0):
            self.op = op
            self.tensor = tensor
            self.peer = peer
            self.group = group
            self.tag = tag

    def _batch_isend_irecv(p2p_op_list):
        reqs = []
        # Enqueue all sends before waiting on recvs to prevent pairwise deadlocks
        for item in p2p_op_list:
            if item.op is dist.isend or item.op is _isend:
                reqs.append(_isend(item.tensor, item.peer, group=item.group, tag=item.tag))
        for item in p2p_op_list:
            if item.op is not dist.isend and item.op is not _isend:
                reqs.append(_irecv(item.tensor, item.peer, group=item.group, tag=item.tag))
        return reqs

    monkeypatch.setattr(dist, "all_reduce", _all_reduce)
    monkeypatch.setattr(dist, "all_gather", _all_gather)
    monkeypatch.setattr(dist, "all_gather_into_tensor", _all_gather_into_tensor)
    monkeypatch.setattr(dist, "reduce_scatter", _reduce_scatter)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", _reduce_scatter_tensor)
    monkeypatch.setattr(dist, "all_to_all_single", _all_to_all_single)
    monkeypatch.setattr(dist, "send", _send)
    monkeypatch.setattr(dist, "recv", _recv)
    monkeypatch.setattr(dist, "isend", _isend)
    monkeypatch.setattr(dist, "irecv", _irecv)
    monkeypatch.setattr(dist, "P2POp", _MockP2POp)
    monkeypatch.setattr(dist, "batch_isend_irecv", _batch_isend_irecv)

    # DeviceGroup / AsyncCommHandler / Executor / CUDA thread-safe CPU hooks
    dg_getter = lambda: world._device_groups[world.current_rank]
    ach_getter = lambda: world._async_handlers[world.current_rank]
    monkeypatch.setattr(nnscaler.runtime.device, "DeviceGroup", dg_getter)
    monkeypatch.setattr(nnscaler.runtime.module, "DeviceGroup", dg_getter)
    monkeypatch.setattr(nnscaler.runtime.adapter.collectives, "DeviceGroup", dg_getter)
    monkeypatch.setattr(nnscaler.runtime.adapter.reducer, "DeviceGroup", dg_getter)
    monkeypatch.setattr(nnscaler.runtime.adapter.nn, "DeviceGroup", dg_getter, raising=False)
    for _ring_mod_name in (
        "sliding_window_attn",
        "zigzag_allgather_attn_varlen",
        "maybe_shuffle",
        "ring_attn_varlen",
        "ring_attn",
        "zigzag_attn",
    ):
        _ring_mod = importlib.import_module(f"nnscaler.customized_ops.ring_attention.{_ring_mod_name}")
        monkeypatch.setattr(_ring_mod, "DeviceGroup", dg_getter, raising=False)
    monkeypatch.setattr(nnscaler.runtime.executor, "AsyncCommHandler", ach_getter)
    monkeypatch.setattr(nnscaler.runtime.adapter.collectives, "AsyncCommHandler", ach_getter)
    monkeypatch.setattr(nnscaler.runtime.executor.Executor, "_detach", _ThreadLocalDict())
    monkeypatch.setattr(nnscaler.runtime.executor.Executor, "_weight_backward_states", _ThreadLocalDict())
    tl_flag = _ThreadLocalRuntimeFlag(nnscaler.flags.RuntimeFlag)
    monkeypatch.setattr(nnscaler.flags, "RuntimeFlag", tl_flag)
    monkeypatch.setattr(nnscaler.runtime.module, "RuntimeFlag", tl_flag, raising=False)
    monkeypatch.setattr(nnscaler.runtime.adapter.reducer, "RuntimeFlag", tl_flag, raising=False)
    monkeypatch.setattr(nnscaler.runtime.executor, "RuntimeFlag", tl_flag, raising=False)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, device=None, *a, **kw: self)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, device=None: self)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda *a, **kw: None)

    yield world


def _load_rank_module_class(gen_savedir: Path, rank: int):
    gencode_path = next(p for p in Path(gen_savedir).rglob(f"gencode{rank}.py") if "_parallel_modules" in p.parts)
    mod_name = f"_yoco_test_genmodel_{abs(hash((str(gencode_path), rank)))}"
    spec = importlib.util.spec_from_file_location(mod_name, gencode_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module, module.GenModel


def _populate_rank_params_from_reference(gen_model: torch.nn.Module, reference: torch.nn.Module):
    ref_params = dict(reference.named_parameters())
    ref_buffers = dict(reference.named_buffers())
    with torch.no_grad():
        for local_name, meta in gen_model._fullmap.items():
            if meta.is_param:
                src = ref_params[meta.orig_name][meta.slicers]
                gen_model.get_parameter(local_name).copy_(src)
            else:
                src_full = ref_params[meta.orig_name] if meta.orig_name in ref_params else ref_buffers[meta.orig_name]
                sliced = src_full[meta.slicers]
                if meta.val_chunks > 1:
                    sliced = sliced / meta.val_chunks
                getattr(gen_model, local_name).copy_(sliced)


def _reconstruct_full_tensors(
    rank_models: list[torch.nn.Module],
    reference: torch.nn.Module,
    *,
    grad: bool,
) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    covered: dict[str, torch.Tensor] = {}
    for name, ref_param in reference.named_parameters():
        if not ref_param.requires_grad:
            continue
        merged[name] = torch.zeros_like(ref_param)
        covered[name] = torch.zeros(ref_param.shape, dtype=torch.bool)

    for model in rank_models:
        for local_name, meta in model._fullmap.items():
            if not meta.is_param:
                continue
            p = model.get_parameter(local_name)
            if not p.requires_grad:
                continue
            val = p.grad if grad else p.detach()
            assert val is not None, f"Rank {model.rank} parameter {local_name} ({meta.orig_name}) has None grad"
            if bool(covered[meta.orig_name][meta.slicers].all().item()):
                # Replicated shard across CP/EP/TP ranks must stay synchronized after sync_grad / optimizer.step
                torch.testing.assert_close(
                    val.detach(),
                    merged[meta.orig_name][meta.slicers],
                    rtol=1e-4,
                    atol=1e-5,
                )
            merged[meta.orig_name][meta.slicers] = val.detach().clone()
            covered[meta.orig_name][meta.slicers] = True

    for name, mask in covered.items():
        assert bool(mask.all().item()), f"Parameter {name} was not fully covered across ranks"
    return merged


@pytest.mark.parametrize(
    "preset,strategy_name,packed_varlen",
    [
        ("micro-yoco-3b", "yoco_cp4", True),
        ("micro-yoco-3b", "yoco_dense_cp2_tp2", True),
        ("micro-yoco-moe", "yoco_moe_cp2_ep2", True),
        ("micro-yoco-3b", "yoco_dense_tp4", False),
        ("micro-yoco-moe", "yoco_moe_expanded_etp4", False),
        ("micro-yoco-dense", "yoco_pp2_cp2", True),
    ],
)
def test_yoco_4rank_collective_training_parity(
    monkeypatch,
    tmp_path: Path,
    preset: str,
    strategy_name: str,
    packed_varlen: bool,
):
    repo_root = Path(nnscaler.__file__).resolve().parent.parent
    strategy_path = repo_root / "examples" / "YOCO" / "strategies" / f"{strategy_name}.json"
    strategy = load_strategy_config(strategy_path)
    world_size = strategy.mesh.plan_ngpus
    nmicros = strategy.mesh.pipeline_nmicros
    assert world_size == 4

    captured: dict[str, Any] = {}
    import examples.YOCO.compile as yoco_driver

    orig_apply = yoco_driver.apply_yoco_rewrites
    orig_parallelize = yoco_driver.parallelize

    def _capture_raw(model, *args, **kwargs):
        captured["raw_golden"] = copy.deepcopy(model)
        return orig_apply(model, *args, **kwargs)

    def _capture_parallelize(model, dummy_args, *args, **kwargs):
        captured["rewritten_ref"] = copy.deepcopy(model)
        captured["gen_savedir"] = Path(kwargs["gen_savedir"])
        return orig_parallelize(model, dummy_args, *args, **kwargs)

    monkeypatch.setattr(yoco_driver, "apply_yoco_rewrites", _capture_raw)
    monkeypatch.setattr(yoco_driver, "parallelize", _capture_parallelize)

    torch.manual_seed(20260405)
    manifest = compile_yoco(
        preset,
        strategy_path,
        tmp_path / "compiled",
        batch_size=2,
        seq_len=32,
        packed_varlen=packed_varlen,
        weightless=False,
        dtype=torch.float32,
    )
    assert manifest["pre_pas_summary"]["num_opaque_fw_ops"] == 0
    assert manifest["codegen_validation"]["all_ranks_present"] is True
    assert manifest["codegen_validation"]["all_steps_ast_clean"] is True

    golden_raw = captured["raw_golden"]
    rewritten_ref = captured["rewritten_ref"]
    golden = YOCOCausalLMTaskWrapper(golden_raw, sum_ce_loss=False)

    rank_modules_and_classes = [
        _load_rank_module_class(captured["gen_savedir"], r) for r in range(world_size)
    ]

    lr = 3e-4
    golden_opt = torch.optim.AdamW(golden.parameters(), lr=lr, weight_decay=0.0)

    with _in_process_dist_context(monkeypatch, world_size) as world:
        rank_models = world.run_ranks(
            lambda r: rank_modules_and_classes[r][1](init_params=False, build_buckets=True, async_op=False)
        )
        for r, rm in enumerate(rank_models):
            _populate_rank_params_from_reference(rm, rewritten_ref)
        rank_opts = [torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.0) for rm in rank_models]

        for step in range(3):
            microbatches = [
                build_dummy_samples(
                    golden_raw.config,
                    batch_size=2,
                    seq_len=32,
                    packed_varlen=packed_varlen,
                    seed=1000 + step * 17 + mb,
                )
                for mb in range(nmicros)
            ]

            golden_opt.zero_grad(set_to_none=True)
            for opt in rank_opts:
                opt.zero_grad(set_to_none=True)
            golden_losses = []
            for mb_samples in microbatches:
                mb_loss = golden(mb_samples)
                mb_loss.backward()
                golden_losses.append(mb_loss.detach())

            def _step_rank(r: int):
                mod, _ = rank_modules_and_classes[r]
                rank_batches = [{k: v.clone() for k, v in mb.items()} for mb in microbatches]
                return mod._train_step(rank_models[r], iter(rank_batches))

            rank_losses = world.run_ranks(_step_rank)
            for r_loss in rank_losses:
                if nmicros == 1:
                    torch.testing.assert_close(r_loss, golden_losses[0], rtol=1e-4, atol=1e-4)
                else:
                    assert len(r_loss) == nmicros
                    for actual_mb, expect_mb in zip(r_loss, golden_losses):
                        torch.testing.assert_close(actual_mb, expect_mb, rtol=1e-4, atol=1e-4)

            merged_grads = _reconstruct_full_tensors(rank_models, rewritten_ref, grad=True)
            golden_params = dict(golden.named_parameters())
            for name, g_actual in merged_grads.items():
                if name.endswith(".experts.gate_proj"):
                    up_name = name[:-len("gate_proj")] + "up_proj"
                    gu_name = name[:-len("gate_proj")] + "gate_up_proj"
                    g_gold = golden_params[gu_name].grad
                    assert g_gold is not None
                    torch.testing.assert_close(
                        torch.cat([g_actual, merged_grads[up_name]], dim=1),
                        g_gold,
                        rtol=1e-4,
                        atol=1e-4,
                        msg=f"step={step} grad {gu_name}",
                    )
                    continue
                if name.endswith(".experts.up_proj"):
                    continue
                g_gold = golden_params[name].grad
                assert g_gold is not None, name
                torch.testing.assert_close(g_actual, g_gold, rtol=1e-4, atol=1e-4, msg=f"step={step} grad {name}")

            golden_opt.step()
            for opt in rank_opts:
                opt.step()

            merged_weights = _reconstruct_full_tensors(rank_models, rewritten_ref, grad=False)
            for name, w_actual in merged_weights.items():
                if name.endswith(".experts.gate_proj"):
                    up_name = name[:-len("gate_proj")] + "up_proj"
                    gu_name = name[:-len("gate_proj")] + "gate_up_proj"
                    w_gold = golden_params[gu_name].detach()
                    torch.testing.assert_close(
                        torch.cat([w_actual, merged_weights[up_name]], dim=1),
                        w_gold,
                        rtol=1e-4,
                        atol=1e-4,
                        msg=f"step={step} weight {gu_name}",
                    )
                    continue
                if name.endswith(".experts.up_proj"):
                    continue
                w_gold = golden_params[name].detach()
                torch.testing.assert_close(w_actual, w_gold, rtol=1e-4, atol=1e-4, msg=f"step={step} weight {name}")
