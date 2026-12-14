# nnScaler Self-Checking Workload (SCW) Verification Report

- **Target Repository**: `github.com/msrasys/nnscaler` (`main` branch, base commit `6837ebea`)
- **Methodology**: *Verifying Distributed Systems with Self-Checking Workloads* ([arXiv:2612.15270v1](https://arxiv.org/pdf/2612.15270v1))
  1. **Self-Checking Workloads (SCWs)**: Executable multi-configuration / multi-rank workloads driving `nnscaler`'s public and cross-package interfaces and asserting end-to-end safety, numerical parity against a sequential single-device reference model, collective deadlock-freedom, tensor ownership/lifetime safety, and crash/checkpoint-reshard durability.
  2. **Staged Interface Specification & Invariant Audit (§3.3)**: Formulating cross-module preconditions, postconditions, and shared state invariants across all 6 subsystem domains (`SCW-1` through `SCW-6`), auditing every implementation path against its specification and callers, and validating defects via deterministic executable reproductions.
  3. **Iterative Check-Log-Fix-Reverify Loop**: Documenting each discovered defect with its full description, violated SCW invariant, and standalone reproduction method before fixing (unless fixing a blocker is required to reach deeper states), followed by fixing all defects and re-running all SCWs until zero defects remain.

---

## SCW Domains & Top-Level Safety Theorems

| SCW ID | Subsystem Scope | Top-Level Safety & Correctness Property |
| :--- | :--- | :--- |
| **SCW-1** | Frontend Tracer, FX Parser, Dynamic Shapes, IR Dimops & RVD Adapters | For any PyTorch module, dynamic/derived shape spec, and legal operator partition, tracing, parsing, partitioning, and RVD redistribution never crash and preserve exact forward values and backward input/parameter gradients against the sequential reference model. |
| **SCW-2** | Pipeline Schedulers, ExecutionPlan, Tensor Lifecycle, Codegen & Executor | For any staged DAG and pipeline schedule (`1f1b`, `gpipe`, `1f1b_interleaved`, `chimera_direct`, `1f1b_plus`, `zero_bubble`, `infer_pipe`), generated code has valid collective/P2P peer ordering, never reads prematurely released/aliased tensor storage, and matches sequential reference outputs and split/monolithic backward gradients. |
| **SCW-3** | Reducer, Buckets, ZeRO-1/2/3, Parallel/Hybrid Optimizers & Global Gnorm | Across sync/async reduction, arbitrary bucketings, `reduce_op`s, shared/frozen/unused weights, ZeRO stages, `HybridOptimizer`, and `clip_gnorm`, reduced gradients, global $L_p$ norms, and post-step weights exactly match the sequential reference model. |
| **SCW-4** | Checkpoint Save, Merge, Direct Rank Load, Dedup & Crash-Reshard Recovery | Saving sharded/deduped model & optimizer state at step $t$ and recovering on the same or any resharded topology (`merge_state_dicts`, `load_merged_state_dict`, `load_from_rank_state_dicts`, `load_deduped_state_dict`, `load_sharded_state_dict`, Direct I/O) preserves exact weights, buffers, and optimizer states for step $t+1$. |
| **SCW-5** | AutoDist (`ModelGraph`, `SPMDSolver`, `PipelineSolver`, Recompute) | Every search space and solver plan produced by `pas_autodist` satisfies memory/mesh/stage invariants, maps cleanly to valid IR partitions, and passes end-to-end SCW parity. |
| **SCW-6** | CLI `Trainer`, `Checkpointer`, `MixedModule` & Lightning Integration | Multi-epoch training, accumulation, dummy-batch padding, LR scheduling, validation, and checkpoint resume execute without error and match reference training trajectories. |

---

## Discovered Issues Catalog

### Round 1 — Comprehensive SCW Audit on `main` (`6837ebea`)

---

### Issue #1 (`SCW-1.1`): `BaseTraceStrategy._place_tensors_to` Drops `mark_dynamic` Metadata on Non-CPU Trace Strategies
- **SCW Domain & Violated Invariant**: `SCW-1` (*Trace-Parse Dynamic Shape Preservation*: dynamic axes marked via `nnscaler.mark_dynamic()` on dummy inputs must survive all trace strategies into `TensorMetadata.dynamic_dims`).
- **Affected Location**: [nnscaler/nnscaler/graph/tracer/trace_strategy.py](nnscaler/nnscaler/graph/tracer/trace_strategy.py#L194)
- **Description**: `BaseTraceStrategy._place_tensors_to` calls `x.to(device).requires_grad_(x.requires_grad)` without calling `copy_dynamic(x, ...)`. Whenever `concrete_trace` runs with `strategy='cuda'` or `strategy='meta'`, moving a CPU input tensor creates a new tensor without `_nnscaler_dynamic_dims`, causing placeholder `TensorMetadata.dynamic_dims` to become `set()`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch
  from nnscaler import mark_dynamic
  from nnscaler.utils import get_dynamic
  from nnscaler.graph.tracer import concrete_trace

  class M(torch.nn.Module):
      def forward(self, x): return x + 1

  x = torch.randn(4, 8)
  mark_dynamic(x, 0)
  gm = concrete_trace(M(), {'x': x}, strategy='cuda', use_operator_patch=False)
  ph = [n for n in gm.graph.nodes if n.op == 'placeholder'][0]
  assert get_dynamic(ph.meta['tensor_meta']) == {0}, f'Lost dynamic_dims: {get_dynamic(ph.meta[\"tensor_meta\"])}'
  "
  ```
  - **Observed Failure**: `AssertionError: Lost dynamic_dims: set()`
- **Status**: Fixed & Verified (see Resolution Summary)

---

### Issue #2 (`SCW-1.2`): `OperatorPatcher.patch_func_helper` Crashes on `lambda` Expressions Containing Function Calls
- **SCW Domain & Violated Invariant**: `SCW-1` (*Frontend Tracing Totality*: valid Python callables invoked in `Module.forward`, including `lambda` helpers, must trace without AST crashes).
- **Affected Location**: [nnscaler/nnscaler/graph/tracer/operator_patcher.py](nnscaler/nnscaler/graph/tracer/operator_patcher.py#L273)
- **Description**: `patch_func_helper` assumes `ast.parse(dedent_src).body[0]` is always an `ast.FunctionDef` with `.body`, `.name`, and `.decorator_list`. When a user module invokes a `lambda` stored on an attribute or variable (e.g. `self.act = lambda t: F.relu(t)`), `new_tree.body[0]` is `ast.Assign` or `ast.Expr`, raising `AttributeError: 'Assign' object has no attribute 'body'`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn, torch.nn.functional as F
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class LambdaMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.fc = nn.Linear(4, 4)
          self.act = lambda t: F.relu(t)
      def forward(self, x):
          return self.act(self.fc(x))

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(LambdaMod(), {'x': torch.randn(2, 4)}, 'dp',
                  ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `AttributeError: 'Assign' object has no attribute 'body'`
- **Status**: Fixed & Verified

---

### Issue #3 (`SCW-1.3`): Explicit Reduction Ops (`Mean`, `Norm`, `TorchAny`, `TorchAll`, `Max`, `Min`, etc.) Crash When Reducing to a 0-D Scalar Tensor
- **SCW Domain & Violated Invariant**: `SCW-1` (*Operator Annotation Soundness*: explicit dimension reductions with `keepdim=False` over all axes of an $N$-D tensor produce valid scalar `['1']` output annotations matching `IRFullTensor` scalar normalization).
- **Affected Locations**: [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L2318), [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L2380), [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L2400), [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L4048), [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L4612)
- **Description**: Unlike `Sum` (which sets `if not eoutput: eoutput = ['1']`), `Norm`, `TorchAny`, `Mean`, `Max`, `Min` (and any similar dim-popping reduction) leave `eoutput = []` when all dimensions are popped with `keepdim=False`. `OpAnno` then parses `-> ` as a zero-output op (losing the output variable in `FxModuleParser` with `KeyError`) or mismatches `(1,)` vs `()` in `Max`/`Min` (`ValueError: find shape inference not match: (1,) vs ()`).
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class MeanAll(nn.Module):
      def __init__(self):
          super().__init__()
          self.p = nn.Parameter(torch.ones(1))
      def forward(self, x):
          return (x * self.p).mean(dim=(0, 1))

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(MeanAll(), {'x': torch.randn(4, 4)}, 'dp',
                  ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `KeyError: "Cannot find var name mean in [...]. Please check whether the variable is from a function that is annotated as no-output."`
- **Status**: Fixed & Verified

---

### Issue #4 (`SCW-1.4`): `EinSum` / `CubeEinSum` Rejects Standard PyTorch `torch.einsum` Equations
- **SCW Domain & Violated Invariant**: `SCW-1` (*Operator Annotation Soundness*: `torch.einsum` mapped in `mapping.py` must accept standard single-character PyTorch einsum subscripts, implicit output subscripts without `'->'`, and ellipsis `'...'` batch dimensions).
- **Affected Location**: [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L339)
- **Description**: `CubeEinSum` splits `equation` on `'->'` unconditionally and splits `lhs` on spaces (`'ij,jk->ik'` becomes single multi-char tokens `'ij'` and `'jk'` instead of per-axis identifiers `'i j, j k -> i k'`), failing on standard PyTorch equations (`'ij,jk->ik'`), implicit output equations (`'ij,jk'`), repeated diagonal subscripts (`'ii->i'`), and ellipsis equations (`'...ik,kj->...ij'`).
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class EinMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.w = nn.Parameter(torch.randn(6, 8))
      def forward(self, a):
          return torch.einsum('ij,jk->ik', a, self.w)

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(EinMod(), {'a': torch.randn(4, 6)}, 'dp',
                  ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `RuntimeError: no matching anno for given annos. op: nnscaler.runtime.function.einsum inputs: ((4, 6), (6, 8)) annos: ['ij+,jk+ -> ik']`
- **Status**: Fixed & Verified

---

### Issue #5 (`SCW-1.5`): `Gather` Unsafely Ties Dynamic Non-Gather Dimensions of `input` and `index`, Causing Silent Wrong Outputs When Partitioned
- **SCW Domain & Violated Invariant**: `SCW-1` (*Partition Soundness*: an axis may only share a partitionable Dimop identifier across two inputs if both inputs are guaranteed to have equal extent on that axis for all valid runtime shapes).
- **Affected Location**: [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L5177)
- **Description**: `torch.gather(input, dim, index)` allows `index.size(d) <= input.size(d)` for `d != dim`. When `input.shape[d] == index.shape[d]` at trace time, `Gather` assigns `index_anno[d] = input_anno[d]` without checking whether either tensor has a dynamic `dim_tracks[d]`. Partitioning along `d` splits `input` into `[0 : N/2]` and `[N/2 : N]` while splitting `index` into `[0 : M/2]` and `[M/2 : M]`; when $M < N$ at runtime, rank 1 gathers from rows `[N/2 : N]` instead of `[M/2 : M]`, silently corrupting outputs!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig, mark_dynamic
  from tests.utils import replace_all_device_with

  class DynGather(nn.Module):
      def __init__(self): super().__init__(); self.p = nn.Parameter(torch.ones(1))
      def forward(self, x, idx): return torch.gather(x * self.p, 1, idx)

  x = torch.randn(8, 4); idx = torch.zeros(8, 2, dtype=torch.long)
  mark_dynamic(x, 0); mark_dynamic(idx, 0)
  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(DynGather(), {'x': x, 'idx': idx}, 'tp',
                  ComputeConfig(2, 2, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `Gather` emits `chunk(idx, dim=0, ranks=[0, 1])` paired with `split_allgather(mul, dim=0, ranks=[0, 1])` on independent dynamic dimensions.
- **Status**: Fixed & Verified

---

### Issue #6 (`SCW-1.6`): `Matmul` and `ScaledDotProductAttention` Reject Valid PyTorch Broadcasted Batch/Head Dimensions
- **SCW Domain & Violated Invariant**: `SCW-1` (*Operator Annotation Completeness*: standard broadcastable batch dimensions in `torch.matmul` and `F.scaled_dot_product_attention` must trace, parse, and partition cleanly).
- **Affected Locations**: [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L374), [nnscaler/nnscaler/graph/function/function.py](nnscaler/nnscaler/graph/function/function.py#L4535)
- **Description**: `Matmul` asserts `tuple(input.shape[:-2]) == tuple(other.shape[:-2])`, rejecting valid broadcasted batched matmuls such as `(2, 1, 3, 4) @ (1, 5, 4, 6) -> (2, 5, 3, 6)`. `ScaledDotProductAttention` reuses `value`'s batch/head identifiers for `query` and `key`, failing alignment when singleton dimensions broadcast (e.g. `q=(2, 3, 4, 8), k=(1, 3, 6, 8), v=(1, 3, 6, 5)`).
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn, torch.nn.functional as F
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class BMat(nn.Module):
      def __init__(self):
          super().__init__()
          self.w = nn.Parameter(torch.randn(1, 5, 4, 6))
      def forward(self, x):
          return torch.matmul(x, self.w)

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(BMat(), {'x': torch.randn(2, 1, 3, 4)}, 'dp',
                  ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `AssertionError: broadcast of matmul (bmm) is not supported` (and `RuntimeError: the exist identifier a value 2 is not equal to the new value 1` for `scaled_dot_product_attention`).
- **Status**: Fixed & Verified

---

### Issue #7 (`SCW-1.7`): `ShapeAnno.create_shape_str` Crashes with `StopIteration` Beyond 26 Dimension Identifiers
- **SCW Domain & Violated Invariant**: `SCW-1` (*Annotation Generator Totality*: `ShapeAnno.create_shape_str` must generate unlimited valid Python identifiers without exhausting a 26-char iterator).
- **Affected Location**: [nnscaler/nnscaler/graph/function/dimops.py](nnscaler/nnscaler/graph/function/dimops.py#L390)
- **Description**: `ShapeAnno.create_shape_str` defaults to `iter(string.ascii_lowercase)` (only 26 identifiers). Ops such as `Gather` share a single iterator across `input` and `index`, crashing with `StopIteration` on 14-D tensors (`14 + 14 = 28 > 26`), and unary ops crash on >26-D tensors.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class G14(nn.Module):
      def __init__(self): super().__init__(); self.p = nn.Parameter(torch.ones(1))
      def forward(self, x, idx): return torch.gather(x * self.p, 0, idx)

  s = (2,) * 14
  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(G14(), {'x': torch.randn(*s), 'idx': torch.zeros(*s, dtype=torch.long)}, 'dp',
                  ComputeConfig(1, 1, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `StopIteration` in `ShapeAnno.create_shape_str`.
- **Status**: Fixed & Verified

---

### Issue #8 (`SCW-1.8`): `RVDLayout.togrid` Raises `ZeroDivisionError` on Zero-Sized Tensor Dimensions
- **SCW Domain & Violated Invariant**: `SCW-1` (*RVD Grid Isomorphism*: `RVDLayout.togrid(ft, RVDLayout.grid(ft, ...))` must succeed for any valid `IRFullTensor`, including zero-extent axes).
- **Affected Location**: [nnscaler/nnscaler/graph/gener/rvd/layout.py](nnscaler/nnscaler/graph/gener/rvd/layout.py#L302)
- **Description**: When `ftensor.shape[dim] == 0` (e.g., an empty dynamic/expert token slice), `RVDLayout.grid` produces subtensors with `snele == 0` and `start == 0`, but `RVDLayout.togrid` evaluates `fnele % snele != 0 or start % snele != 0`, raising `ZeroDivisionError`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch
  from nnscaler.ir.tensor import IRFullTensor
  from nnscaler.graph.gener.rvd.layout import RVDLayout
  ft = IRFullTensor((0, 8), name='empty', dtype=torch.float32)
  g = RVDLayout.grid(ft, r=1, v=1, dims=(1, 2))
  subs = list(g.mat.flatten())
  for i, s in enumerate(subs): s._device = (i,)
  RVDLayout.togrid(ft, subs)
  "
  ```
  - **Observed Failure**: `ZeroDivisionError: integer division or modulo by zero`
- **Status**: Fixed & Verified

---

### Issue #9 (`SCW-2.1`): Split Backward (`backward_input` + `backward_weight`) Silently Drops Gradients for Stage Parameters Disconnected from Stage Inputs
- **SCW Domain & Violated Invariant**: `SCW-2` (*Split-Backward Equivalence*: `backward_input` followed by `backward_weight` must produce identical input AND parameter gradients to `torch.autograd.backward` for all differentiable stage outputs).
- **Affected Location**: [nnscaler/nnscaler/runtime/_patch_torch_pipelining_backend.py](nnscaler/nnscaler/runtime/_patch_torch_pipelining_backend.py#L119)
- **Description**: `get_param_groups` only creates parameter backward groups for nodes intersecting paths between `outputs` and `inputs` (`stage_inputs`). When a stage output (or additive/auxiliary loss term) depends on a trainable `nn.Parameter` without passing through a grad-requiring stage activation input, that parameter is omitted from `param_groups`, leaving `p.grad = None` after `backward_weight`!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch, torch.nn as nn
  from nnscaler.runtime.executor import Executor
  p = nn.Parameter(torch.tensor([2.0]))
  x = torch.tensor([1.5], requires_grad=True)
  o1, o2 = Executor.fexecute('seg', lambda t: (2.0 * t, 3.0 * p), x, requires_grad=True)
  dx = Executor.backward_input('seg', (x,), (o1, o2), (torch.ones_like(o1), torch.ones_like(o2)), (p,))
  Executor.backward_weight('seg', (p,))
  assert p.grad is not None and torch.allclose(p.grad, torch.tensor([3.0])), f'Got p.grad={p.grad}'
  "
  ```
  - **Observed Failure**: `AssertionError: Got p.grad=None`
- **Status**: Fixed & Verified

---

### Issue #10 (`SCW-2.2`): Split Backward (`stage_backward_weight`) Crashes on Custom Python `torch.autograd.Function` (`PyNode`) Boundaries
- **SCW Domain & Violated Invariant**: `SCW-2` (*Split-Backward Equivalence*: stages containing custom `torch.autograd.Function` ops, including differentiable adapters and custom kernels, must not crash during `backward_weight`).
- **Affected Location**: [nnscaler/nnscaler/runtime/_patch_torch_pipelining_backend.py](nnscaler/nnscaler/runtime/_patch_torch_pipelining_backend.py#L334)
- **Description**: During `stage_backward_weight`, constructing `GradientEdge(grad_fn, 0)` or passing a `PyNode` (`torch.autograd.function.BackwardCFunction`) to `torch.autograd.backward` / `Variable._execution_engine.run_backward` accesses `_input_metadata` or re-runs `PyNode` improperly on PyTorch 2.10, raising `RuntimeError: Attribute '_input_metadata' is invalid for this instance of _C._FunctionBase`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch, torch.nn as nn
  from nnscaler.runtime.executor import Executor
  class CustomLinear(torch.autograd.Function):
      @staticmethod
      def forward(ctx, x, w): ctx.save_for_backward(x, w); return x @ w.t()
      @staticmethod
      def backward(ctx, go):
          x, w = ctx.saved_tensors
          return (go @ w if ctx.needs_input_grad[0] else None), (go.t() @ x if ctx.needs_input_grad[1] else None)
  w = nn.Parameter(torch.randn(3, 4))
  x = torch.randn(2, 4, requires_grad=True)
  out = Executor.fexecute('seg', lambda t: CustomLinear.apply(t, w), x, requires_grad=True)
  Executor.backward_input('seg', (x,), (out,), (torch.ones_like(out),), (w,))
  Executor.backward_weight('seg', (w,))
  "
  ```
  - **Observed Failure**: `RuntimeError: Attribute '_input_metadata' is invalid for this instance of _C._FunctionBase.`
- **Status**: Fixed & Verified

---

### Issue #11 (`SCW-2.3`): Pipeline Schedulers (`1f1b`, `gpipe`, `1f1b_interleaved`, `1f1b_plus`, `chimera_direct`) Crash When a Prefix Stage Has No Backward Mirror
- **SCW Domain & Violated Invariant**: `SCW-2` (*Schedule Totality*: pipeline schedulers must support stages with `fseg.mirror is None`, e.g., frozen vision/audio encoders or preprocessing stages, just as `zero_bubble` does).
- **Affected Locations**: [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L207), [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L235), [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L393), [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L459), [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L499)
- **Description**: When an early pipeline stage has no trainable parameters and no grad-requiring inputs (`fseg.mirror is None`), `sched_1f1b`, `sched_1f1b_interleaved`, `sched_1f1b_plus`, `sched_gpipe`, and `sched_chimera_direct` unconditionally pass `fseg.mirror` (`None`) into `sched.add_segment(...)`, crashing in `Block.__init__` with `AssertionError: Expected IRCell, but got <class 'NoneType'>: None`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class FrozenPrefixPP(nn.Module):
      def __init__(self):
          super().__init__()
          self.f1 = nn.Linear(4, 4, bias=False); self.f1.weight.requires_grad = False
          self.f2 = nn.Linear(4, 4, bias=False); self.f2.weight.requires_grad = False
          self.head = nn.Linear(4, 4, bias=False)
      def forward(self, data):
          return self.head(torch.relu(self.f2(self.f1(data)))).sum()

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(FrozenPrefixPP(), {'data': torch.randn(2, 4)}, 'pp',
                  ComputeConfig(2, 2, use_end2end=True, trace_strategy='cpu',
                                pas_config={'pipeline_nmicros': 2, 'pipeline_nstages': 2, 'pipeline_scheduler': '1f1b'}),
                  gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `AssertionError: Expected IRCell, but got <class 'NoneType'>: None`
- **Status**: Fixed & Verified

---

### Issue #12 (`SCW-2.4`): `PredefinedSched.sched_1f1b_plus` Raises `IndexError` on a Trailing All-Device Segment
- **SCW Domain & Violated Invariant**: `SCW-2` (*Schedule Totality*: `sched_1f1b_plus` must handle all-device TP/loss segments at the tail of `fsegs` without indexing out of bounds).
- **Affected Location**: [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L403)
- **Description**: `sched_1f1b_plus` computes `next_seg = fsegs[fsegs.index(tp_seg) + 1]` for every `tp_seg` spanning all graph devices. When a replicated/TP loss or reduction segment appears after the last pipeline stage, `fsegs.index(tp_seg) + 1 == len(fsegs)`, raising `IndexError`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn, nnscaler
  from nnscaler import parallelize, ComputeConfig
  from nnscaler.graph.segment import IRSegment
  from nnscaler.graph.schedule.predefined import PredefinedSched
  from tests.utils import replace_all_device_with

  class M(nn.Module):
      def __init__(self):
          super().__init__()
          self.l1 = nn.Linear(8, 8, bias=False); self.l2 = nn.Linear(8, 8, bias=False)
      def forward(self, data): return self.l2(self.l1(data)).sum()

  def pas(graph, cfg):
      fnodes = graph.select(ntype=nnscaler.ir.IRFwOperation)
      dl = graph.select(ntype=nnscaler.ir.IRDataOperation)[0]
      graph.staging([fnodes[0], fnodes[1], fnodes[2]])
      segs = [s for s in graph.select(ntype=IRSegment, flatten=False) if s.isfw()]
      for i, d_rep in enumerate(graph.replicate(dl, 2)): graph.assign(d_rep, i)
      for n in segs[0].nodes(): graph.assign(n, 0)
      for n in segs[1].nodes(): graph.assign(n, 1)
      for n in segs[2].nodes():
          r0, r1 = graph.replicate(n, 2)
          graph.assign(r0, 0); graph.assign(r1, 1)
      graph.bind_schedule(PredefinedSched.sched_1f1b_plus(graph, 2, 2))
      return graph

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(M(), {'data': torch.randn(4, 8)}, pas,
                  ComputeConfig(2, 2, use_end2end=True, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `IndexError: list index out of range`
- **Status**: Fixed & Verified

---

### Issue #13 (`SCW-3.1` / `SCW-4`): Critical ZeRO-3 Silent Data Corruption & Checkpoint Merge Failure on 1-Element (`shape == (1,)`) Parameters
- **SCW Domain & Violated Invariant**: `SCW-3` & `SCW-4` (*ZeRO-3 Parameter Gathering Parity & Checkpoint Round-Trip*: every rank in a ZeRO-3 subgroup must gather the full parameter before forward/backward and reconstruct the owner shard during `merge_state_dicts` and `load_from_rank_state_dicts`, even when `info.shape == (1,)`).
- **Affected Locations**: [nnscaler/nnscaler/runtime/adapter/reducer.py](nnscaler/nnscaler/runtime/adapter/reducer.py#L1467), [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L632), [nnscaler/nnscaler/runtime/checkpoint.py](nnscaler/nnscaler/runtime/checkpoint.py#L320)
- **Description**: Under ZeRO-3 across $Z \ge 2$ ranks, a parameter of shape `(1,)` (e.g. a learnable gate/temperature `nn.Parameter(torch.tensor([3.5]))`) has `chunk_size = 1`: rank 0 holds `tensor([3.5])` (`start=0, end=1`) and rank $r > 0$ holds zero-padded `tensor([0.0])` (`start=0, end=0`, padded to shape `(1,)`).
  1. `Bucket.prefetch_param` checks `if param.shape == info.shape: return`, which is `True` (`(1,) == (1,)`) on all ranks! All ranks skip `all_gather_into_tensor`, so rank $r > 0$ **silently runs forward and backward with `0.0` instead of `3.5`**!
  2. `CubeModule.merge_partial_states` checks `if dest_tensor.shape == partial_tensor.shape:` instead of checking `zero3_param_metadata`, treating rank 1's padded `[0.0]` shard as a full replica and crashing `merge_state_dicts` with `ValueError: Conflict in merging gate from rank 1`!
  3. `_ModuleStateReader._read_model_region` checks `if zero3 is not None and tuple(data.shape) != tuple(meta.sub_shape):`, likewise misclassifying the padded ZeRO-3 shard as an unsharded full tensor in `load_from_rank_state_dicts`!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/pytest -q tests/test_scw_verification.py -k test_scw_4gpu_zero3_odd_shapes_and_reshard
  ```
  (Or standalone 2-GPU inline script via `torchrun --nproc_per_node=2`:)
  ```python
  import tempfile, torch, torch.distributed as dist, torch.nn as nn, nnscaler
  from nnscaler import ComputeConfig, build_optimizer, merge_state_dicts, parallelize

  class GateMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.gate = nn.Parameter(torch.tensor([3.5]))
          self.fc = nn.Linear(4, 4, bias=False)
      def forward(self, data):
          return (self.fc(data) * self.gate).sum()

  nnscaler.init()
  with tempfile.TemporaryDirectory() as d:
      dist.broadcast_object_list([d], src=0)
      pm = parallelize(GateMod(), {'data': torch.randn(2, 4)}, 'dp',
                       ComputeConfig(1, 2, use_end2end=True, use_zero=3),
                       gen_savedir=d, reuse='override' if dist.get_rank() == 0 else 'match').cuda()
      opt = build_optimizer(pm, torch.optim.AdamW, lr=1e-2)
      x = torch.ones(2, 4, device='cuda')
      loss = pm.train_step([x])[0]  # Rank 1 computes 0.0 on unpatched main!
      opt.step()
      msds = [None, None]; dist.all_gather_object(msds, pm.state_dict())
      merge_state_dicts(msds)       # Raises ValueError: Conflict in merging gate from rank 1!
  ```
  - **Observed Failures**:
    - Forward/Backward: `AssertionError: Rank 1 ZeRO-3 loss 0.0 != expected -30.299579620361328`
    - Checkpoint Merge: `ValueError: Conflict in merging gate from rank 1`
- **Status**: Fixed & Verified

---

### Issue #14 (`SCW-3.2`): `MixedPrecisionAdamW` Applies Weight Decay and Advances State on Unused Parameters (`grad=None`)
- **SCW Domain & Violated Invariant**: `SCW-3` (*Optimizer Reference Parity*: parameters with `grad is None` must not be modified or state-stepped by `MixedPrecisionAdam` / `MixedPrecisionAdamW`, matching `torch.optim.AdamW`).
- **Affected Location**: [nnscaler/nnscaler/runtime/f16_optimizer.py](nnscaler/nnscaler/runtime/f16_optimizer.py#L171)
- **Description**: `_sync_f16_grads_to_fp32` sets `p32.grad = torch.zeros_like(p.data, dtype=torch.float)` whenever `p.grad is None`. Because `p32.grad` is a zero tensor rather than `None`, `torch.optim.AdamW.step()` applies decoupled weight decay `p32 *= (1 - lr * weight_decay)` and initializes/increments `step`, `exp_avg`, and `exp_avg_sq` for unused parameters.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch, torch.nn as nn
  from nnscaler.runtime.f16_optimizer import MixedPrecisionAdamW
  p_used = nn.Parameter(torch.tensor([2.0], dtype=torch.float16, device='cuda'))
  p_unused = nn.Parameter(torch.tensor([5.0], dtype=torch.float16, device='cuda'))
  opt = MixedPrecisionAdamW([p_used, p_unused], lr=0.1, weight_decay=0.1)
  p_used.grad = torch.tensor([0.5], dtype=torch.float16, device='cuda')
  p_unused.grad = None
  opt.step()
  assert p_unused.item() == 5.0, f'Unused param decayed to {p_unused.item()}'
  "
  ```
  - **Observed Failure**: `AssertionError: Unused param decayed to 4.94921875`
- **Status**: Fixed & Verified

---

### Issue #15 (`SCW-3.3`): `ParallelModule.clip_gnorm()` Asserts on Runtime-Frozen Parameters and `calcuate_gnorm([], device=None)` Raises `IndexError`
- **SCW Domain & Violated Invariant**: `SCW-3` (*Global Gnorm Safety*: `clip_gnorm` and `calcuate_gnorm` must ignore `requires_grad=False` parameters and handle empty parameter lists gracefully, matching `torch.nn.utils.clip_grad_norm_`).
- **Affected Locations**: [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L394), [nnscaler/nnscaler/runtime/gnorm.py](nnscaler/nnscaler/runtime/gnorm.py#L150), [nnscaler/nnscaler/runtime/gnorm.py](nnscaler/nnscaler/runtime/gnorm.py#L269)
- **Description**: `CubeModule.parameters_for_calc_gnorm` includes parameters without filtering `param.requires_grad`, causing `prepare_for_grad_clip` (`assert param.requires_grad`) to fail whenever any parameter is frozen after module creation. Additionally, `calcuate_gnorm([], device=None)` indexes `params[0].device` on an empty list, raising `IndexError`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  from nnscaler.runtime.gnorm import calcuate_gnorm
  calcuate_gnorm([], device=None)
  "
  ```
  and runtime parameter freezing before `pm.clip_gnorm(1.0)` (`next(pm.parameters()).requires_grad_(False); pm.clip_gnorm(1.0)`).
  - **Observed Failures**: `IndexError: list index out of range` and `AssertionError` in `prepare_for_grad_clip`.
- **Status**: Fixed & Verified

---

### Issue #16 (`SCW-3.4`): `HybridOptimizer` Crashes When a Pipeline Stage Has Parameters in Only a Subset of Configured `param_groups`, and `MixedPrecisionF16OptimizerMixin` Rejects Multiple `param_groups`
- **SCW Domain & Violated Invariant**: `SCW-3` (*Distributed Optimizer Composability*: `HybridOptimizer` and `MixedPrecisionAdam`/`AdamW` must support multi-group weight-decay/LR configurations across pipeline stages where individual stages hold subsets of parameter groups).
- **Affected Locations**: [nnscaler/nnscaler/runtime/hybrid_optimizer.py](nnscaler/nnscaler/runtime/hybrid_optimizer.py#L197), [nnscaler/nnscaler/runtime/f16_optimizer.py](nnscaler/nnscaler/runtime/f16_optimizer.py#L207)
- **Description**: In `HybridOptimizer.__init__`, if a rank only has local parameters mapped to 1 of 2 configured `param_groups` of a sub-optimizer (e.g., stage 0 has `Linear` weights in group 0 and stage 1 has `Linear` weights in group 1), `len(pg_2_params) == 1` triggers `if len(sub_opt_config.param_groups) > 1: raise ValueError("Expected at most 1 param group, got 2")`. Furthermore, `MixedPrecisionF16OptimizerMixin._unfold_params` raises `ValueError("MixedPrecisionF16OptimizerMixin only supports one param group")` when passed multiple parameter groups.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch, torch.nn as nn
  from nnscaler.runtime.hybrid_optimizer import HybridOptimizer
  from nnscaler.runtime.f16_optimizer import MixedPrecisionAdamW
  p0 = nn.Parameter(torch.randn(4, device='cuda', dtype=torch.float16))
  p1 = nn.Parameter(torch.randn(4, device='cuda', dtype=torch.float16))
  MixedPrecisionAdamW([{'params': [p0], 'weight_decay': 0.0}, {'params': [p1], 'weight_decay': 0.1}], lr=1e-2)
  HybridOptimizer([p0], {p0: (0, 0)}, config={'optimizers': [{'type': torch.optim.AdamW, 'options': {'lr': 1e-2}, 'param_groups': [{'weight_decay': 0.0}, {'weight_decay': 0.1}]}]})
  "
  ```
  - **Observed Failures**: `ValueError: MixedPrecisionF16OptimizerMixin only supports one param group` and `ValueError: Expected at most 1 param group, got 2`.
- **Status**: Fixed & Verified

---

### Issue #17 (`SCW-3.5`): `HybridLRScheduler.__init__` Silently Ignores `last_epoch`
- **SCW Domain & Violated Invariant**: `SCW-3` (*Scheduler Resume Contract*: passing `last_epoch` to `HybridLRScheduler` must forward `last_epoch` to child schedulers).
- **Affected Location**: [nnscaler/nnscaler/runtime/hybrid_optimizer.py](nnscaler/nnscaler/runtime/hybrid_optimizer.py#L401)
- **Description**: `HybridLRScheduler.__init__(self, optimizer, config, last_epoch: int = -1)` accepts `last_epoch` in its signature, but constructs every child scheduler without passing `last_epoch=last_epoch` (unless overridden in `options`), resetting `last_epoch` to `0`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch, torch.nn as nn
  from nnscaler.runtime.hybrid_optimizer import HybridOptimizer, HybridLRScheduler
  p = nn.Parameter(torch.tensor([1.0]))
  opt = torch.optim.SGD([{'params': [p], 'initial_lr': 0.1}], lr=0.1)
  ho = object.__new__(HybridOptimizer); ho.optimizers = [opt]
  hs = HybridLRScheduler(ho, {'schedulers': [{'type': torch.optim.lr_scheduler.StepLR, 'options': {'step_size': 2, 'gamma': 0.5}}]}, last_epoch=4)
  assert hs.schedulers[0].last_epoch == 5, f'Got {hs.schedulers[0].last_epoch}'
  "
  ```
  - **Observed Failure**: `AssertionError: Got 0`
- **Status**: Fixed & Verified

---

### Issue #18 (`SCW-4.1`): ZeRO Optimizer Merge, Dedup Broadcast, and Trimmed Broadcast Crash/Deadlock When `step` Is a Python `int` or `float`
- **SCW Domain & Violated Invariant**: `SCW-4` (*Checkpoint Durability & Format Compatibility*: optimizer state merging and dedup/trimmed broadcasting must handle both tensor and scalar Python `int`/`float` `step` values, matching `_ModuleStateReader.read_optimizer`).
- **Affected Locations**: [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L901), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L3552), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L3861)
- **Description**: `CubeModule.merge_opt_state_dicts` calls `bucket_states[0]['step'].cpu().clone()` unconditionally in the ZeRO branch, raising `AttributeError: 'int' object has no attribute 'cpu'` when `step` is an `int`/`float`. Similarly, `_broadcast_opt_state` and `_send_trimmed_opt_state_dict` assume every entry in `state[param_id]` is a `torch.Tensor` with `.shape`, `.dtype`, and `.to()`, crashing on rank 0 while peer ranks hang in `dist.broadcast`!
- **Complete Reproduction**:
  ```python
  # Run with: torchrun --nproc_per_node=2 --standalone
  import tempfile, torch, torch.distributed as dist, torch.nn as nn, nnscaler
  from nnscaler import ComputeConfig, build_optimizer, deduped_state_dict, load_deduped_state_dict, merge_state_dicts, parallelize

  class M(nn.Module):
      def __init__(self): super().__init__(); self.fc = nn.Linear(8, 8)
      def forward(self, data): return self.fc(data).sum()

  nnscaler.init()
  with tempfile.TemporaryDirectory() as d:
      dist.broadcast_object_list([d], src=0)
      pm = parallelize(M(), {'data': torch.randn(4, 8)}, 'dp',
                       ComputeConfig(1, 2, use_end2end=True, use_zero=1),
                       gen_savedir=d, reuse='override' if dist.get_rank() == 0 else 'match').cuda()
      opt = build_optimizer(pm, torch.optim.AdamW, lr=1e-2)
      pm.train_step([torch.randn(4, 8, device='cuda')]); opt.step()
      for st in opt.state.values(): st['step'] = int(st['step'].item())
      msds, osds = [None, None], [None, None]
      dist.all_gather_object(msds, pm.state_dict()); dist.all_gather_object(osds, opt.state_dict())
      merge_state_dicts(msds, osds)
      dm, do = deduped_state_dict(pm, opt)
      load_deduped_state_dict(pm, dm, opt, do)
  ```
  - **Observed Failure**: `AttributeError: 'int' object has no attribute 'cpu'` (and distributed hang in `load_deduped_state_dict`).
- **Status**: Fixed & Verified

---

### Issue #19 (`SCW-4.2`): `Checkpointer.copy_for_rank` Destroys Existing `last`/`best` Checkpoints Before Validating Source, and `Trainer._save_checkpoint` Races Async Serialization Runners
- **SCW Domain & Violated Invariant**: `SCW-4` (*Crash-Safe Checkpoint Publication*: publishing `last`/`best` must never delete an existing valid checkpoint before verifying the new source checkpoint exists on disk and async serialization writes are flushed).
- **Affected Locations**: [nnscaler/nnscaler/cli/serialization.py](nnscaler/nnscaler/cli/serialization.py#L329), [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L884)
- **Description**: `Checkpointer.copy_for_rank` calls `self.remove_for_rank(dst, rank)` *before* checking `if not src_f.exists(): raise FileNotFoundError(...)` or `if symlink and src.parent != dst.parent: raise ValueError(...)`. Furthermore, `Trainer._save_checkpoint` invokes `copy_for_rank` for `last` and `best` immediately after `self.checkpointer.save(...)` without waiting for async `SerializationRunner` writes to complete.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch
  from pathlib import Path
  from nnscaler.cli.serialization import Checkpointer
  with tempfile.TemporaryDirectory() as d:
      ckpt = Checkpointer(format='pt')
      last = Path(d) / 'last'; last.mkdir()
      torch.save({'ok': 1}, last / '0.ckpt')
      try: ckpt.copy_for_rank(Path(d) / 'missing', last, rank=0)
      except FileNotFoundError: pass
      assert (last / '0.ckpt').exists(), 'Existing last/0.ckpt was deleted!'
  "
  ```
  - **Observed Failure**: `AssertionError: Existing last/0.ckpt was deleted!`
- **Status**: Fixed & Verified

---

### Issue #20 (`SCW-4.3`): Safetensors Serializer Silently Corrupts Dtype of Aliased Views Instead of Rejecting Non-Identical Shared Storage, and Strips `state_dict._metadata`
- **SCW Domain & Violated Invariant**: `SCW-4` (*Serialization Round-Trip Fidelity*: `nnscaler.runtime.serialization.save` / `load` with `format='safetensors'` must never silently corrupt tensor `dtype` on shared storage views—raising `RuntimeError` consistently with `test_bad_shared_params`—and must preserve `OrderedDict._metadata` for PyTorch `load_state_dict(..., strict=True)`).
- **Affected Locations**: [nnscaler/nnscaler/runtime/serialization.py](nnscaler/nnscaler/runtime/serialization.py#L102), [nnscaler/nnscaler/utils.py](nnscaler/nnscaler/utils.py#L299)
- **Description**:
  1. `save(..., format='safetensors')` deduplicates tensors by `(o.data_ptr(), o.shape, o.stride())` without `o.dtype`, falsely aliasing an `int32` view of a `float32` buffer to the `float32` tensor's `_Index` and silently reloading it as `float32` instead of rejecting non-identical shared memory with `RuntimeError`.
  2. `transform_recursively` reconstructs `OrderedDict` / `dict` without copying PyTorch's `_metadata` attribute on `state_dict`, causing `BatchNorm1d.load_state_dict(..., strict=True)` after safetensors reload to fall back to version-1 legacy behavior and silently ignore missing `num_batches_tracked`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from pathlib import Path
  from nnscaler.runtime.serialization import save, load
  with tempfile.TemporaryDirectory() as d:
      x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
      save({'f': x, 'i': x.view(torch.int32)}, Path(d) / 'a.safetensors', format='safetensors')
      out = load(Path(d) / 'a.safetensors', format='safetensors')
      assert out['i'].dtype == torch.int32, f'Silently corrupted dtype to {out[\"i\"].dtype}'
  "
  ```
  and:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch.nn as nn
  from pathlib import Path
  from nnscaler.runtime.serialization import save, load
  with tempfile.TemporaryDirectory() as d:
      sd = nn.BatchNorm1d(4).state_dict(); del sd['num_batches_tracked']
      save(sd, Path(d) / 'bn.safetensors', format='safetensors')
      nn.BatchNorm1d(4).load_state_dict(load(Path(d) / 'bn.safetensors', format='safetensors'), strict=True)
  "
  ```
  - **Observed Failures**:
    - `AssertionError: Silently corrupted dtype to torch.float32`
    - `BatchNorm1d.load_state_dict(..., strict=True)` failed to raise `RuntimeError` on missing `num_batches_tracked`.
- **Status**: Fixed & Verified

---

### Issue #21 (`SCW-4.4`): `nnscaler.cli.checkpoint` (`distribute`) Crashes When Stateful DataLoader `state_dict` Contains Multi-Element Tensors
- **SCW Domain & Violated Invariant**: `SCW-4` (*Offline Checkpoint Distribution Totality*: distributing a merged checkpoint to sharded rank checkpoints must safely compare nested tensor states in `dataloader` `state_dict`s).
- **Affected Location**: [nnscaler/nnscaler/cli/checkpoint.py](nnscaler/nnscaler/cli/checkpoint.py#L112)
- **Description**: `_sharded_from_merged_state_dict` evaluates `all(dataloader_states[i] == dataloader_states[0] for i in range(1, len(dataloader_states)))`. When `dataloader_states` contains any multi-element `torch.Tensor` (such as a PyTorch RNG state `ByteTensor` of length 5056), Python `dict.__eq__` evaluates `bool(tensor_a == tensor_b)` and raises `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch
  s0 = {'rng': torch.arange(4)}
  s1 = {'rng': torch.arange(4)}
  _ = (s0 == s1)
  "
  ```
  invoked at [nnscaler/nnscaler/cli/checkpoint.py](nnscaler/nnscaler/cli/checkpoint.py#L112).
  - **Observed Failure**: `RuntimeError: Boolean value of Tensor with more than one value is ambiguous`
- **Status**: Fixed & Verified

---

### Issue #22 (`SCW-5.1`): Critical `sys.modules` Collision Across Distinct `gen_savedir` Directories Silently Loads the Wrong ParallelModule Class
- **SCW Domain & Violated Invariant**: `SCW-5` (*Isolation of `gen_savedir` Artifacts*: `parallelize(..., gen_savedir=dir2)` must never load generated code from a different `gen_savedir=dir1` or falsely report `dir2` as already loaded).
- **Affected Locations**: [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L613), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L715), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L1311)
- **Description**: `_prepare_namespace` constructs `namespace = f'_parallel_modules.{qualname}.{instance_name}'` independent of `gen_savedir`. Once `dir1` is imported under `_parallel_modules`, Python binds `_parallel_modules.__path__` and `sys.modules['_parallel_modules.<qualname>._.gencode0']` to `dir1`. A subsequent `parallelize(..., gen_savedir=dir2)` with default `reuse='match'` generates DP code into `dir2`, then calls `importlib.import_module(module_name)` (or `sys.modules.get(module_name)`), **silently returning `dir1`'s TP module class**! With `reuse='override'`, `_is_any_gencode_loaded(namespace)` falsely raises `RuntimeError: Output directory dir2/... is already loaded` even when `dir2` is completely empty!
- **Complete Reproduction**:
  ```python
  # Run with: torchrun --nproc_per_node=2 --standalone
  import tempfile, torch, torch.distributed as dist, torch.nn as nn, nnscaler
  from pathlib import Path
  from nnscaler import ComputeConfig, parallelize

  class M(nn.Module):
      def __init__(self): super().__init__(); self.fc = nn.Linear(8, 8, bias=False)
      def forward(self, x): return self.fc(x)

  nnscaler.init()
  with tempfile.TemporaryDirectory() as d:
      dist.broadcast_object_list([d], src=0)
      pm_tp = parallelize(M(), {'x': torch.randn(4, 8)}, 'tp', ComputeConfig(2, 2),
                          gen_savedir=Path(d) / 'tp', reuse='override' if dist.get_rank() == 0 else 'match')
      pm_dp = parallelize(M(), {'x': torch.randn(4, 8)}, 'dp', ComputeConfig(1, 2),
                          gen_savedir=Path(d) / 'dp', reuse='match')
      assert [ tuple(p.shape) for p in pm_dp.parameters() ] == [(8, 8)], \
          f'Silently loaded TP shapes {[tuple(p.shape) for p in pm_dp.parameters()]}!'
  ```
  - **Observed Failure**: `AssertionError: Silently loaded TP shapes [(4, 8)]!`
- **Status**: Fixed & Verified

---

### Issue #23 (`SCW-5.2`): `parallelize(reuse='match' / 'moo')` Ignores Changes to `pas_policy` and `dummy_forward_args`
- **SCW Domain & Violated Invariant**: `SCW-5` (*Cache Soundness*: cached code reuse must invalidate or reject on policy or traced input-signature/shape/dynamic-dim changes).
- **Affected Locations**: [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L779), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L1502)
- **Description**: `_prepare_and_check_reusable` checks `ComputeConfig.safe_equals(old_config, compute_config)` without recording or comparing `pas_policy` or the normalized metadata (`shape`, `dtype`, `dynamic_dims`, structure) of `dummy_forward_args`. Calling `parallelize(..., 'tp', cfg, gen_savedir=d)` followed by `parallelize(..., 'dp', cfg, gen_savedir=d, reuse='match')` silently reuses the TP-sharded module instead of raising/regenerating; changing input shapes under `reuse='match'` similarly reuses stale static shapes.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import ComputeConfig, parallelize
  from tests.utils import replace_all_device_with

  class M(nn.Module):
      def __init__(self): super().__init__(); self.fc = nn.Linear(8, 8, bias=False)
      def forward(self, x): return self.fc(x)

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      cfg = ComputeConfig(2, 2, trace_strategy='cpu')
      parallelize(M(), {'x': torch.randn(4, 8)}, 'tp', cfg, gen_savedir=d, load_module=False)
      parallelize(M(), {'x': torch.randn(4, 8)}, 'dp', cfg, gen_savedir=d, reuse='match', load_module=False)
  "
  ```
  - **Observed Failures**:
    - `parallelize(..., 'dp', ..., reuse='match')` silently returned without raising `RuntimeError` despite cached `'tp'` artifacts.
    - Changing `{'x': torch.randn(16, 8)}` under `reuse='match'` silently reused `(4, 8)` static artifacts.
- **Status**: Fixed & Verified

---

### Issue #24 (`SCW-5.3`): `pas_pp` / `pas_hybrid` Crashes with `IndexError` When `nstages > len(forward_ops)`, and `ComputeConfig` Divides by `zero_ngroups=0` Before Validation
- **SCW Domain & Violated Invariant**: `SCW-5` (*Policy & Config Validation*: invalid stage counts or `zero_ngroups <= 0` must raise clear `ValueError`s rather than `IndexError` / `ZeroDivisionError`).
- **Affected Locations**: [nnscaler/nnscaler/policies.py](nnscaler/nnscaler/policies.py#L209), [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L308)
- **Description**:
  1. `pas_hybrid` splits `ops` into `nstages` chunks via `divide(ops, nstages)` and indexes `s[0]` on each chunk; when `len(ops) < nstages`, trailing chunks are empty `[]`, raising `IndexError: list index out of range`.
  2. `ComputeConfig.__post_init__` evaluates `(self.runtime_ngpus // self.plan_ngpus) % self.zero_ngroups != 0` at line 308 *before* checking `if self.zero_ngroups <= 0:` at line 318, raising `ZeroDivisionError` when `zero_ngroups=0`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  from nnscaler import ComputeConfig
  ComputeConfig(1, 1, use_zero=1, zero_ngroups=0)
  "
  ```
  and calling `parallelize` with `pas_policy='pp'` and `pipeline_nstages=4` on a 1-op `nn.Linear(8, 8, bias=False)` model.
  - **Observed Failures**: `ZeroDivisionError: integer division or modulo by zero` and `IndexError: list index out of range`.
- **Status**: Fixed & Verified

---

### Issue #25 (`SCW-5.4`): AutoDist & `@compile` Defects (Graph Anchors, `recompute_modules` Attribute Paths, Non-Power-of-Two Cost Lookup, Mixed Frozen/Trainable Op Weights, `mem_constraint` Double-Scaling, and `@compile` Rank Stranding)
- **SCW Domain & Violated Invariant**: `SCW-5` (*AutoDist & Compiler Soundness*: `pas_autodist` and `@compile` must handle graph anchors, module attribute paths in `recompute_modules`, arbitrary device counts, mixed-grad ops, accurate byte bounds, and distributed compile failure propagation).
- **Affected Locations**:
  1. [nnscaler/nnscaler/autodist/model_graph.py](nnscaler/nnscaler/autodist/model_graph.py#L559) (`reconstruct_scope_tree` skips `IRGraphAnchor` while advancing `idx`, desynchronizing scope intervals from `operator_list` indices and raising `RuntimeError: [0, 2] not in [1, 3]`).
  2. [nnscaler/nnscaler/autodist/model_graph.py](nnscaler/nnscaler/autodist/model_graph.py#L705) (`init_recompute_nodes` builds scope names from `module_type.__name__` instead of qualified module attribute paths, so `recompute_modules='encoder'` fails to match `self.encoder`).
  3. [nnscaler/nnscaler/autodist/cost_database.py](nnscaler/nnscaler/autodist/cost_database.py#L405) (`query_comm_time` looks up `intra_{dev_num}.json`, raising `KeyError: 'intra_3.json'` when `dev_num` is not a bundled power of two, and `profile_ops` blocks indefinitely on `results.get()` if a profiling worker exits early).
  4. [nnscaler/nnscaler/autodist/spmd_solver.py](nnscaler/nnscaler/autodist/spmd_solver.py#L658) (`calc_partition_cost` asserts all parameter inputs of an op have identical `requires_grad` instead of charging weight-update communication only to trainable weights).
  5. [nnscaler/nnscaler/autodist/apis.py](nnscaler/nnscaler/autodist/apis.py#L84) (`parallelize_graph` multiplies `autodist_config.memory_constraint`—already in bytes—by `1024 * 1024 * 1024` a second time).
  6. [nnscaler/nnscaler/compiler.py](nnscaler/nnscaler/compiler.py#L199) (`@compile` runs tracing/policy only on local rank 0 without broadcasting compile failure status before peer ranks enter `gather`/`barrier`).
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn, nnscaler
  from nnscaler import ComputeConfig, parallelize
  from tests.utils import replace_all_device_with

  class AnchorMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.encoder = nn.Linear(8, 8, bias=False)
          self.head = nn.Linear(8, 8, bias=False)
      def forward(self, data):
          x = self.encoder(data)
          nnscaler.graph.parser.register.anchor('mid')
          return self.head(x).sum()

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(AnchorMod(), {'data': torch.randn(4, 8)}, 'autodist',
                  ComputeConfig(2, 2, use_end2end=True, trace_strategy='cpu',
                                pas_config={'mem_constraint': 4, 'recompute_modules': 'encoder'}),
                  gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failures**: `RuntimeError: [0, 2] not in [1, 3]`, `KeyError: 'intra_3.json'`, and `recompute_modules='encoder'` failing to match `self.encoder`.
- **Status**: Fixed & Verified

---

### Issue #26 (`SCW-6.1`): Dummy Padding Microbatches in `ParallelModule.train_step` Mutate Stateful Module Buffers (`BatchNorm`)
- **SCW Domain & Violated Invariant**: `SCW-6` (*Dummy Microbatch Transparency*: dummy microbatches marked with `is_dummy_batch[i] == True` exist solely to satisfy static microbatch schedule counts and must not corrupt running buffers such as `BatchNorm` `running_mean` / `running_var` / `num_batches_tracked`).
- **Affected Location**: [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L1884)
- **Description**: When `is_dummy_batch[idx]` is `True`, `ParallelModule.train_step` zeroes the loss for gradient accumulation (`loss * 0.0`), but executes the forward pass with persistent/non-persistent buffers unprotected, mutating `BatchNorm` `running_mean`, `running_var`, and `num_batches_tracked` on fabricated dummy inputs!
- **Complete Reproduction**:
  ```python
  # Run with: torchrun --nproc_per_node=2 --standalone
  import tempfile, torch, torch.distributed as dist, torch.nn as nn, nnscaler
  from nnscaler import ComputeConfig, parallelize

  class BNMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.fc = nn.Linear(8, 8, bias=False)
          self.bn = nn.BatchNorm1d(8)
      def forward(self, data):
          return self.bn(self.fc(data)).sum()

  nnscaler.init()
  with tempfile.TemporaryDirectory() as d:
      dist.broadcast_object_list([d], src=0)
      pm = parallelize(BNMod(), {'data': torch.randn(4, 8)}, 'dp',
                       ComputeConfig(1, 2, use_end2end=True, pas_config={'pipeline_nmicros': 2}),
                       gen_savedir=d, reuse='override' if dist.get_rank() == 0 else 'match').cuda()
      x_real = torch.ones(4, 8, device='cuda')
      x_dummy = torch.full((4, 8), 1000.0, device='cuda')
      pm.train_step([x_real, x_dummy], is_dummy_batch=[False, True])
      for k, b in pm.named_buffers():
          if 'num_batches_tracked' in k:
              assert b.item() == 1, f'Dummy microbatch incremented {k} to {b.item()}!'
  ```
  - **Observed Failure**: `AssertionError: Dummy microbatch incremented bn_num_batches_tracked_... to 2!`
- **Status**: Fixed & Verified

---

### Issue #27 (`SCW-6.2`): `Trainer` Checkpoint, Epoch `LRScheduler`, `TrainStatus.best_loss`, RNG State, Pruning & Logger Defects
- **SCW Domain & Violated Invariant**: `SCW-6` (*Trainer Crash-Resume Equivalence & Checkpoint Safety*: saving and resuming training at epoch/step boundaries must produce identical LR schedules, RNG streams, and `best` checkpoint selection to uninterrupted training, without deleting unrelated files, breaking `torch.load(..., weights_only=True)`, or misrouting logs).
- **Affected Locations**:
  1. [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L1171) & [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L1419): Epoch-end checkpoints are saved inside `_train_epoch` *before* `self.lr_scheduler.step()` is called in `_train()`, so resuming at an epoch boundary replays the previous epoch's LR! Conversely, hitting `max_train_steps` mid-epoch exits `_train_epoch` and erroneously calls `self.lr_scheduler.step()` on an incomplete epoch.
  2. [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L156) & [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L1189): `TrainStatus` defines `best_loss = float('inf')` *without* a type annotation, so `dataclasses.asdict(self.train_status)` omits `best_loss` from checkpoints; and the no-validation branch saves `best` without updating `self.train_status.best_loss = loss`, causing every subsequent step checkpoint to overwrite `best` even when loss increases 400x!
  3. [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L773) & [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L1426): `_load_checkpoint` skips restoring `rng_states` from merged checkpoints even when `len(rng_states) == world_size`, and `_get_rng_states` / `_try_resume_rng_states` omit Python `random` and `numpy.random` states seeded by `init_env` (note: NumPy MT19937 state must be serialized as pure Python primitives so PyTorch >= 2.6 `torch.load(..., weights_only=True)` remains compatible).
  4. [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L934): `_expire_checkpoints` treats all subdirectories under `save_dir` (except `'best'`/`'last'`) as checkpoints, crashing on non-hyphenated subdirectories or deleting unrelated user directories matching `*-<int>`.
  5. [nnscaler/nnscaler/cli/trainer.py](nnscaler/nnscaler/cli/trainer.py#L539) & [nnscaler/nnscaler/cli/loggers/tensorboard.py](nnscaler/nnscaler/cli/loggers/tensorboard.py#L14): `log_metrics` uses `step = step or self.train_status.finished_train_steps` (ignoring explicit `step=0`), and `TensorBoardLogger` stores `SummaryWriter`s in a class-level `_writers: Dict[str, SummaryWriter] = {}` keyed only by `tag`, colliding across distinct logger instances/directories!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/pytest -q tests/test_scw_verification.py -k test_scw3_4_5_6_helpers
  ```
  - **Observed Failures**:
    - `Epoch StepLR resume diverged from uninterrupted run on fc1_weight_20: max_diff=0.00377`
    - `TrainStatus.best_loss missing from asdict(train_status): {'finished_train_steps': 0}`
    - `Trainer overwrote best checkpoint with worse-loss step 2 (loss=100.0) instead of keeping step 1 (loss=0.25)!`
    - `Second TensorBoardLogger wrote 0 event files ... because global _writers['train'] cached closed writer!`
    - `Trainer.log_metrics(..., step=0) logged step=10 instead of 0!`
- **Status**: Fixed & Verified

---

### Issue #28 (`SCW-6.3`): `NnScalerStrategy.broadcast` / `reduce` Crash Before Process-Group Init and `mixed_module.py` Clobbers Custom `__new__`
- **SCW Domain & Violated Invariant**: `SCW-6` (*Lightning & MixedModule Lifecycle Safety*: uninitialized process-group fallbacks in `NnScalerStrategy` must return inputs without raising, and `parallelize_model` in `mixed_module.py` must restore original `__new__` methods on target classes).
- **Affected Locations**: [nnscaler/nnscaler/integration/lightning/pytorch/strategy.py](nnscaler/nnscaler/integration/lightning/pytorch/strategy.py#L394), [nnscaler/nnscaler/integration/lightning/pytorch/strategy.py](nnscaler/nnscaler/integration/lightning/pytorch/strategy.py#L422), [nnscaler/nnscaler/cli/mixed_module.py](nnscaler/nnscaler/cli/mixed_module.py#L424)
- **Description**:
  1. Unlike `NnScalerStrategy.barrier()`, `broadcast()` and `reduce()` execute `assert torch.distributed.get_backend() == "nccl"` *before* `if not _distributed_is_initialized(): return ...`, raising `ValueError: Default process group has not been initialized` when called pre-init.
  2. `mixed_module.py` overwrites `m.__new__ = _default_new` in `_restore_new()` without saving any custom `__new__` originally defined on `m.__dict__`, permanently breaking subsequent instantiations of custom-`__new__` `nn.Module` subclasses.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import torch
  from nnscaler import ComputeConfig
  from nnscaler.integration.lightning.pytorch.strategy import NnScalerStrategy
  s = NnScalerStrategy(compute_config=ComputeConfig(1, 1, use_end2end=True), pas_policy='dp')
  s.broadcast('hello')
  s.reduce(torch.tensor([1.0]))
  "
  ```
  - **Observed Failure**: `ValueError: Default process group has not been initialized, please make sure to call init_process_group.`
- **Status**: Fixed & Verified

---

### Round 2 — Deep Unblocked SCW Audit

---

### Issue #29 (`SCW-2.5`): `PlanBase._place_dataloader` Captures Stale Loop Variable `block.span`, Crashing Multi-Span Schedules (`chimera_direct`) or Misordering DataLoaders
- **SCW Domain & Violated Invariant**: `SCW-2` (*Schedule Topological & Span Safety*: `DataLoader` blocks must be placed at `step` prior to their consumer block's start step and within `[0, self.nsteps - 1]` for non-consumer ranks, independent of unrelated block spans).
- **Affected Location**: [nnscaler/nnscaler/graph/schedule/schedplan.py](nnscaler/nnscaler/graph/schedule/schedplan.py#L482)
- **Description**: Uncovered during Round-2 SCW testing of `chimera_direct` end-to-end pipelines after fixing Issue #11. Inside `PlanBase._place_dataloader`, nested helper `insert_block(dl, mid, step)` accidentally indexes `self._step_blocks[step + block.span - 1]` using the leaked loop variable `block` from the outer `for block in blocks:` loop!
  1. On stages that do not directly consume `dl` (e.g. stages 1–3 in pipeline parallelism), line 504 calls `insert_block(dl, mid, self.nsteps - 1)` *outside* the `block` loop. In schedules whose last visited block has `span > 1` (such as `chimera_direct`, where backward blocks have `span = 2`), `step + block.span - 1 == self.nsteps`, crashing with `IndexError: list index out of range`!
  2. Even on consumer stages, if the first consumer block has `block.span > 1`, `step + block.span - 1 > step`, placing `dl_block` *after* `block`'s start step in `topo_sort()` so the segment executes before `next(dataloader)`!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn
  from nnscaler import parallelize, ComputeConfig
  from tests.utils import replace_all_device_with

  class FourLinearPP(nn.Module):
      def __init__(self):
          super().__init__()
          self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(4)])
      def forward(self, data):
          x = data
          for l in self.layers: x = l(x)
          return x.sum()

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(FourLinearPP(), {'data': torch.randn(4, 8)}, 'pp',
                  ComputeConfig(4, 4, use_end2end=True, trace_strategy='cpu',
                                pas_config={'pipeline_nmicros': 2, 'pipeline_nstages': 4, 'pipeline_scheduler': 'chimera_direct'}),
                  gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `IndexError: list index out of range` in `PlanBase._place_dataloader -> insert_block`.
- **Status**: Fixed & Verified

---

### Issue #30 (`SCW-2.6`): `PredefinedSched.sched_1f1b_plus` Calls Non-Existent `sched.segments(step)` Method When Scheduling Any Full-Device TP Segment
- **SCW Domain & Violated Invariant**: `SCW-2` (*Schedule Totality*: `sched_1f1b_plus` must validly insert leading, interior, and trailing full-device `tp_fsegs` into `SchedulePlan` using `sched.blocks(step)`).
- **Affected Location**: [nnscaler/nnscaler/graph/schedule/predefined.py](nnscaler/nnscaler/graph/schedule/predefined.py#L409)
- **Description**: Uncovered immediately after fixing Issue #12 (`IndexError` on trailing `tp_seg`), which unblocked entry into the `tp_fsegs` step-insertion loop of `PredefinedSched.sched_1f1b_plus`. Inside that loop, `sched_1f1b_plus` calls `sched.segments(step)`, a stale method name that does not exist on `PlanBase` / `SchedulePlan` (whose method is `sched.blocks(step)`), crashing every `1f1b_plus` graph that actually contains a full-device `tp_seg` with `AttributeError: 'SchedulePlan' object has no attribute 'segments'`.
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/python -c "
  import tempfile, torch, torch.nn as nn, nnscaler
  from nnscaler import parallelize, ComputeConfig
  from nnscaler.graph.segment import IRSegment
  from nnscaler.graph.schedule.predefined import PredefinedSched
  from tests.utils import replace_all_device_with

  class LeadTPPlusPP(nn.Module):
      def __init__(self):
          super().__init__()
          self.tp_emb = nn.Linear(8, 8, bias=False)
          self.s0 = nn.Linear(8, 8, bias=False)
          self.s1 = nn.Linear(8, 8, bias=False)
      def forward(self, data):
          return self.s1(self.s0(self.tp_emb(data))).sum()

  def pas(graph, cfg):
      fnodes = graph.select(ntype=nnscaler.ir.IRFwOperation)
      dl = graph.select(ntype=nnscaler.ir.IRDataOperation)[0]
      graph.staging([fnodes[0], fnodes[1], fnodes[2]])
      segs = [s for s in graph.select(ntype=IRSegment, flatten=False) if s.isfw()]
      for i, d_rep in enumerate(graph.replicate(dl, 2)): graph.assign(d_rep, i)
      for n in segs[0].nodes():
          for i, sub in enumerate(graph.partition(n, n.algorithm('dim'), idx=0, dim=0, num=2)): graph.assign(sub, i)
      for n in segs[1].nodes(): graph.assign(n, 0)
      for n in segs[2].nodes(): graph.assign(n, 1)
      graph.bind_schedule(PredefinedSched.sched_1f1b_plus(graph, 2, 2))
      return graph

  with tempfile.TemporaryDirectory() as d, replace_all_device_with('cpu'):
      parallelize(LeadTPPlusPP(), {'data': torch.randn(4, 8)}, pas,
                  ComputeConfig(2, 2, use_end2end=True, trace_strategy='cpu'), gen_savedir=d, load_module=False)
  "
  ```
  - **Observed Failure**: `AttributeError: 'SchedulePlan' object has no attribute 'segments'`
- **Status**: Fixed & Verified

---

### Issue #31 (`SCW-4.5`): Outer Parameter-Merge Loop in `CubeModule.merge_opt_state_dicts` Calls `.cpu()` on Non-Tensor `step` Before Non-Tensor Type Guard
- **SCW Domain & Violated Invariant**: `SCW-4` (*Checkpoint Durability & Format Compatibility*: both the inner ZeRO bucket reducer merge AND the outer full-parameter assembly loop in `merge_opt_state_dicts` must support non-tensor `int`/`float` `step` values).
- **Affected Location**: [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L1011)
- **Description**: Uncovered during Round-2 distributed ZeRO-3 checkpoint merge SCW testing after fixing Issue #13 and Issue #18. Once `_merge_opt_zero` returned `opt_states['step']` as a Python `int`, execution reached the outer parameter-slice assembly loop in `CubeModule.merge_opt_state_dicts` (line 1011), where `if state_name == 'step':` preceded `if not isinstance(value, torch.Tensor):` (line 1020) and called `value.cpu()` unconditionally, raising `AttributeError: 'int' object has no attribute 'cpu'`.
- **Complete Reproduction**:
  Run the `torchrun --nproc_per_node=2` snippet in Issue #18 above with `use_zero=3`.
  - **Observed Failure**: `AttributeError: 'int' object has no attribute 'cpu'`
- **Status**: Fixed & Verified

---

### Issue #32 (`SCW-4.6`): ZeRO-3 Optimizer State Merge (`_retrieve_param_opt_state`) Wraps Around Into Trailing Zero-Padded Ranks When `param.numel() < zero_size`
- **SCW Domain & Violated Invariant**: `SCW-4` (*ZeRO-3 Optimizer Checkpoint Round-Trip*: merging ZeRO-3 optimizer states must stop reading ranks once all `param_numel` elements of a parameter have been assembled, ignoring trailing zero-padded slots on higher ranks when `param_numel <= (zero_size - 1) * chunk_size`).
- **Affected Location**: [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L890)
- **Description**: Uncovered immediately after fixing Issue #31 unblocked ZeRO-3 optimizer bucket merging. In `CubeModule.merge_opt_state_dicts -> _retrieve_param_opt_state`, for `zero_version == 3`, each rank in `bucket_states` holds a `chunk_size = ceil(param_numel / zero_size)` slice (`fill_len = pend - pstart = chunk_size`). Whenever `param_numel <= (len(bucket_states) - 1) * chunk_size` (for example, `shape == (1,)` on $\ge 2$ ZeRO-3 ranks, or `shape == (2,)` / `(3,)` on 4 ZeRO-3 ranks), trailing ranks hold pure zero-padding (`start == end` in `ReducerParamInfo`). Instead of breaking when `fill_start >= param_numel` (as `_ModuleStateReader._optimizer_sources` in [checkpoint.py](nnscaler/nnscaler/runtime/checkpoint.py#L379) does via `if lo >= total: break`), line 894 wraps `fill_start = fill_start % param_numel` back to `0` and asserts that the trailing rank's zero-padded `exp_avg` equals rank 0's nonzero `exp_avg`, raising `ValueError: Conflict in merging optimizer state for param with shape ...`!
- **Complete Reproduction**:
  ```bash
  PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/pytest -q tests/test_scw_verification.py -k test_scw_4gpu_zero3_odd_shapes_and_reshard
  ```
  - **Observed Failure**: `ValueError: Conflict in merging optimizer state for param with shape (1,)`
- **Status**: Fixed & Verified

---

### Issue #33 (`SCW-3.6`): `build_optimizer` Crashes and Causes Distributed Deadlocks on Active Pipeline Stages With Zero Local Trainable Parameters (e.g., Tied Output Stages or Frozen Prefix Stages)
- **SCW Domain & Violated Invariant**: `SCW-3` (*Distributed Optimizer Totality*: `build_optimizer` must succeed symmetrically across all ranks of a valid parallelized model, including active pipeline stages whose parameters are owned by another stage via `multiref` weight tying or whose local layers are frozen).
- **Affected Location**: [nnscaler/nnscaler/parallel.py](nnscaler/nnscaler/parallel.py#L2234)
- **Description**: Uncovered during Round-3 4-GPU `zero_bubble` SCW testing on a 4-stage model where stage 0 and stage 3 share a tied linear weight (`self.shared`). `auto_multiref` places `shared.weight` on stage 0 (rank 0) and forwards it to stage 3 (rank 3), leaving rank 3 active in forward/backward with zero local `nn.Parameter`s (`offset == 0`). Calling `build_optimizer(pm, torch.optim.AdamW, lr=1e-2)` raises `RuntimeError: No trainable parameter found for optimizer on rank 3` on rank 3 while ranks 0–2 succeed and block forever in P2P pipeline communication! The same failure occurs on frozen-prefix pipeline stages (stage 0 has `requires_grad=False`). Passing `[{'params': []}]` (for standard PyTorch / `MixedPrecision` optimizers) or `[]` (for `HybridOptimizer`) when `local_params` is empty constructs a valid zero-parameter optimizer group that cleanly participates in `zero_grad()`, `clip_gnorm()`, `step()`, `state_dict()`, `merge_state_dicts()`, and `load_from_rank_state_dicts()`.
- **Complete Reproduction**:
  ```python
  # Run with: torchrun --nproc_per_node=4 --standalone
  import tempfile, torch, torch.distributed as dist, torch.nn as nn, nnscaler
  from nnscaler import ComputeConfig, build_optimizer, parallelize

  class TiedFourStageMod(nn.Module):
      def __init__(self):
          super().__init__()
          self.shared = nn.Linear(8, 8, bias=False)
          self.mid1 = nn.Linear(8, 8, bias=False)
          self.mid2 = nn.Linear(8, 8, bias=False)
      def forward(self, data):
          return self.shared(torch.relu(self.mid2(torch.relu(self.mid1(self.shared(data)))))).sum()

  nnscaler.init()
  with tempfile.TemporaryDirectory() as d:
      dist.broadcast_object_list([d], src=0)
      pm = parallelize(TiedFourStageMod(), {'data': torch.randn(4, 8)}, 'pp',
                       ComputeConfig(4, 4, use_end2end=True,
                                     pas_config={'pipeline_nmicros': 4, 'pipeline_nstages': 4, 'pipeline_scheduler': 'zero_bubble'}),
                       gen_savedir=d, reuse='override' if dist.get_rank() == 0 else 'match').cuda()
      opt = build_optimizer(pm, torch.optim.AdamW, lr=1e-2)
      pm.train_step([torch.randn(4, 8, device='cuda') for _ in range(4)])
      opt.step()
  ```
  - **Observed Failure**: `RuntimeError: No trainable parameter found for optimizer on rank 3` on rank 3 + distributed deadlock on ranks 0–2.
- **Status**: Fixed & Verified

---

### Issue #34 (`SCW-3.7` / `SCW-4.7`): ZeRO-3 Shard Offset Computation Produces `start > end` (`end - start < 0`) on Higher Ranks When `z3_rank * chunk_size > param.numel()`, Corrupting Shard Sizes Across Runtime and Checkpointing
- **SCW Domain & Violated Invariant**: `SCW-3` & `SCW-4` (*ZeRO-3 Equal-Chunk Partition Invariant*: for every rank $r \in [0, Z)$ in a ZeRO-3 subgroup of size $Z$, $0 \le \text{start}_r \le \text{end}_r \le N$ and the padded shard length equals $\text{chunk\_size} = \lceil N / Z \rceil$).
- **Affected Locations**: [nnscaler/nnscaler/runtime/adapter/reducer.py](nnscaler/nnscaler/runtime/adapter/reducer.py#L1212), [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L661), [nnscaler/nnscaler/runtime/module.py](nnscaler/nnscaler/runtime/module.py#L2281), [nnscaler/nnscaler/runtime/checkpoint.py](nnscaler/nnscaler/runtime/checkpoint.py#L329)
- **Description**: Uncovered during Round-3 4-GPU ZeRO-3 adversarial SCW testing with parameter sizes $N \in \{1, 2, 3, 5\}$ across $Z = 4$ GPUs. In `Reducer.build_buckets`, `chunk_size = ceil(N / Z)`, `start = self._z3_rank * chunk_size`, and `end = min(start + chunk_size, N)` — **without clamping `start` to `min(..., N)`**!
  - For $N = 1, Z = 4$ (`chunk_size = 1`): rank 2 gets `start = 2, end = 1` (`end - start = -1`), and rank 3 gets `start = 3, end = 1` (`end - start = -2`).
  - For $N = 5, Z = 4$ (`chunk_size = 2`): rank 3 gets `start = 6, end = 5` (`end - start = -1`).
  - Consequently, `padding = chunk_size - (end - start)` evaluates to `chunk_size + (start - end) > chunk_size` (e.g., padding a 0-element slice to length `2` or `3` instead of `chunk_size = 1`, or to length `3` instead of `chunk_size = 2`), allocating mismatched per-rank parameter shard sizes in `Reducer` AND causing `ParallelModule.load_merged_state_dict` / `trim_merged_state_dict` to crash with `RuntimeError: The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 0`!
- **Complete Reproduction**:
  ```bash
  LD_LIBRARY_PATH="/home/yomia/src/nnscaler/.venv/lib/python3.10/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH=/home/yomia/src/nnscaler /home/yomia/src/nnscaler/.venv/bin/pytest -q \
    tests/test_scw_verification.py -k test_scw_4gpu_zero3_odd_shapes_and_reshard
  ```
  - **Observed Failure**: `RuntimeError: The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 0` on rank 2 and `size of tensor a (3) must match size of tensor b (5)` on rank 3.
- **Status**: Fixed & Verified

---

## 3. Final Verification & Resolution Summary

All **34 issues** (`#1`–`#34`) across all six Self-Checking Workload domains (`SCW-1` through `SCW-6`) have been documented with standalone reproductions, fixed at their root causes, and verified to pass with **0 remaining SCW or regression failures**:

| SCW Domain | Issues Resolved | End-to-End Verification & Regression Coverage |
| :--- | :--- | :--- |
| **`SCW-1` Frontend, IR, Dimops & RVD** | `#1`–`#8` | `tests/test_scw_verification.py` + `tests/ir`, `tests/graph` (542 tests passed, 0 failed) |
| **`SCW-2` Pipeline Schedulers, ExecPlan & Split-Backward** | `#9`–`#12`, `#29`, `#30` | `1f1b`, `gpipe`, `1f1b_plus`, `1f1b_interleaved`, `chimera_direct`, `zero_bubble` (1-GPU, 2-GPU, 4-GPU) + `tests/execplan`, `tests/codegen` (0 failed) |
| **`SCW-3` Reducer, ZeRO-1/3, Gnorm & Optimizers** | `#13`–`#17`, `#33`, `#34` | 2-GPU & 4-GPU ZeRO-1/ZeRO-3 odd-shape parity, `MixedPrecisionAdamW`, `HybridOptimizer`, `HybridLRScheduler`, active 0-param stages + `tests/runtime` (795 tests passed, 0 failed) |
| **`SCW-4` Checkpoint Save, Merge, Dedup & Direct Reshard** | `#18`–`#21`, `#31`, `#32` | Sharded/deduped/merged/trimmed-broadcast/direct-reshard (`ZeRO-3 4-GPU -> TP=2xDP=2 ZeRO-1`) + `tests/parallel_module/test_checkpoint*.py`, `test_rank_checkpoint.py` (0 failed) |
| **`SCW-5` `parallelize()` Cache, Policies, AutoDist & `@compile`** | `#22`–`#25` | `gen_savedir` isolation, `reuse='match'/'moo'` policy & input signatures, `pas_autodist`, `@compile` error propagation + `tests/autodist`, `tests/compiler`, `tests/parallel_module/test_override.py` (0 failed) |
| **`SCW-6` CLI `Trainer`, `MixedModule`, Loggers & Lightning** | `#26`–`#28` | Dummy microbatch buffer isolation, `Trainer` epoch LR/RNG/`best_loss`/pruning, `TensorBoardLogger`, `NnScalerStrategy` + `tests/cli`, `tests/integration` (0 failed) |
