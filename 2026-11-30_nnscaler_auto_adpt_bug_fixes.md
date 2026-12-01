# nnScaler `auto_adpt` 20 项问题修复说明

- **基线版本**：`auto_adpt` 分支（`8cf5ff0b`，2026-11-27）
- **参考问题报告**：`2026-11-28_nnscaler_auto_adpt_bug_report_1811.md`
- **自测脚本目录**：`nnscaler_known_issues/`
- **修复日期**：2026-11-30

---

## 〇、后续修改（分支 fix/auto-adpt-known-issues-followup）

在本文记录的修复之上，逐条和另一份修复对比后，取了每条更好的做法；第 6、7、19、20 条的下文描述以本节为准：

| 编号 | 现在的做法 | 为什么 |
| --- | --- | --- |
| 5 | 注解沿用本文的做法（含 norm）；全维归约只有 `keepdim=True` 时才写出 `dim=None, keepdim=True` | `torch.any(x, dim=None, ...)` 在 PyTorch 2.0 上会报错（把 None 当成维度名），`torch.any(x)` 必须原样生成 |
| 6 | `IRAdapterGener.check_zigzag_order`：在 zigzag 顺序的行未恢复就到达模块输出、与未重排张量在同一序列维对齐（如直接算标量 loss），或进入依赖顺序的序列算子（切片/`cumsum`/非 zigzag 注意力等）时报错；按对齐通信组逐 rank 校验 `unshuffle` 与 `shuffle` 的切法一致（支持跨流水阶段） | 既放行合法的逐行重聚（`shuffle → 复制的 linear → unshuffle`）和跨 PP 阶段恢复，又拦截标量归约掩盖下的行错位与错误切法的 `unshuffle` |
| 7 | 生成代码在运行时调用 `check_fake_requires_grad`，替身的 requires_grad 和真函数不一致时第一次训练步就报错；编译时的提示降为 info | 告警不能阻止多卡悄悄丢梯度；对 GLM 的 `glm_dsa_index_mask`（no_grad 算子，替身正确）也会告警 |
| 12 | `dtype` 只在给了时才写出 | 不改已有 cumsum 的生成代码 |
| 17 | 缓存键包含非张量的位置参数和关键字参数；没有这类参数的算子保持原来的键；函数参数按名字记 | 旧的耗时库仍能用；函数的 repr 带地址，每次运行都会变 |
| 19 | 只有结果被某一段或图输出用到（含经过别的未分组算子间接用到）时才报错，没用到的只告警 | 没用到的算子不运行也不出错，不必拒绝 |
| 20 | 读形状不再写成常数；`local_shape_reads`（配合 `autoref` 对仅读形状分支的分片对齐）让每张卡直接读本卡已有的空间分片、Row-TP 部分和分片、权重分片或跨 PP 阶段分片并乘以切分份数（`full_shape` / `full_size` / `full_len`） | 保留 `constant_folding=False` 动态维语义，同时消除激活 `all_gather`、Row-TP 额外 `all_reduce`、权重因 `multiref` 退化整张量存储及跨 PP×TP 阶段多余 `all_gather` |
| 测试 | `test_zero_grad_with_unmanaged_parameters_without_grad` 结束时恢复 `RuntimeFlag` | `build_optimizer` 把 `skip_reducer` 设成 True，排在后面的两个 reducer 测试因此失败 |

其余各条（1–4、8–11、13–16、18）保持本文的做法。

## 一、总体结论与问题归因

1. **问题来源归因**：
   - **19 / 20 项（#1–#7、#9–#20）** 为 `nnscaler` 主干（`main` 基线 `4769c57d`）早已存在的框架历史问题（涉及算子签名/注解、代码发射、布局检查、调度校验、ZeRO-3 分片、checkpoint 序列化、profiler 缓存等）。
   - **1 / 20 项（#8）** 为 `auto_adpt` 分支新增的 `examples/{Deepseek,qwen3p5}/ops/moe_ops.py` 融合 grouped-GEMM GPU 分支引入（本卡专家分到 0 个 token 时直接返回无计算图边的 `new_zeros`）。
2. **修复完成度**：
   - 按紧急程度分为 **P0（5 项）→ P1（12 项）→ P2（3 项）** 全部完成修复或编译期安全拦截/告警。
   - `nnscaler_known_issues/run_checks.py` **20 / 20 全部转为“已修好”**（还在 0，没跑成 0）。
   - `nnscaler_known_issues/examples_audit.py --set full` **20 / 20 个四模型并行配置全部“没问题”**，原报告中因读切分张量形状触发的约 530 处多余 `all_gather` 全部降为 **0 处**。

---

## 二、修复总览表

| 优先级 | 编号 | 问题简述 | 修改文件 | 修复方式 | 状态 |
| :---: | :---: | --- | --- | --- | :---: |
| **P0** | 8 | 融合 grouped-GEMM 本卡无 token 时梯度断开 | `examples/{Deepseek,qwen3p5}/ops/moe_ops.py` | 用空切片 `[:0].sum()` 将输入、路由权重与专家权重零值连回计算图 | 已修好 |
| **P0** | 15 | safetensors 去重漏看 `dtype` / `device` | `nnscaler/runtime/serialization.py` | 去重键补齐 `(data_ptr, shape, stride, dtype, device)` | 已修好 |
| **P0** | 13 | ZeRO-3 切参数时末尾 rank 起点越界 | `nnscaler/runtime/adapter/reducer.py` | `start = min(rank * chunk_size, param.numel())`，统一补齐长度 | 已修好 |
| **P0** | 6 | zigzag 重排张量被按普通行切重分布 | `nnscaler/graph/gener/gen.py` | 新增 `_validate_zigzag_layouts`，在同组 `unshuffle` 前拒绝重分布或直接汇总 | 已修好（报错拦截） |
| **P0** | 5 | `sum/mean/any/norm` 全维归约丢 `keepdim=True` | `nnscaler/graph/function/function.py` | `dim=None` 分支保留 `keepdim` 与 `['1'] * ndim` 注解，标量兜底为 `['1']` | 已修好 |
| **P1** | 7 | 不核对自定义算子 `fake_fn` 输出的 `requires_grad` | `nnscaler/graph/parser/converter.py` | `_checked_fake_fn` 对有可微输入但浮点/复数输出不可微的替身发一次性编译告警 | 已修好（编译告警） |
| **P1** | 19 | 流水线自定义策略漏分读样本元数据的顶层算子 | `nnscaler/graph/schedule/schedplan.py` | `SchedulePlan.apply` 检查未归入任何 `IRSegment` 的顶层算子并明确报错 | 已修好（报错拦截） |
| **P1** | 14 | `zero_grad(set_to_none=False)` 遇到空梯度崩溃 | `nnscaler/parallel.py` | 先判断 `elif p.grad is not None:` 再执行 `detach_()` / `zero_()` | 已修好 |
| **P1** | 16 | 懒加载遍历 `list/tuple` 拿到内部 `_Index` | `nnscaler/runtime/serialization.py` | `_LazyContainer.__iter__` 对列表/元组逐项调 `self._v` 懒加载，字典仍遍历键 | 已修好 |
| **P1** | 1 | `torch.softmax` / `Tensor.softmax` 多传 `_stacklevel` | `nnscaler/graph/function/function.py` | 仅在 `signature == 'torch.nn.functional.softmax'` 时传递 `_stacklevel` | 已修好 |
| **P1** | 2 | `torch.squeeze(x)` 被写成 `squeeze(x, dim=None)` | `nnscaler/graph/function/function.py` | `dim is None` 时不发射 `dim` 参数；全挤成 0 维标量时输出注解用 `['1']` | 已修好 |
| **P1** | 3 | 生成模块未导入常量 `nan` | `nnscaler/codegen/module/module.py` | 生成文件头部改为 `from numpy import inf, nan` | 已修好 |
| **P1** | 4 | numpy 标量常量被原样写成 `np.float64(...)` | `nnscaler/codegen/emit.py` | `_safe_repr_value` 对 `isinstance(val, np.generic)` 先 `.item()` 转原生标量 | 已修好 |
| **P1** | 9 | 多负轴归约先排序后换算导致删错轴 | `nnscaler/graph/function/function.py` | `Sum` / `Norm` / `TorchAny` 先按原秩将负轴换算为非负轴，再逆序 `pop` | 已修好 |
| **P1** | 10 | `torch.bitwise_not` 错映射成 `BitwiseOr` | `nnscaler/graph/parser/mapping.py` | 映射表修正为 `function.BitwiseNot` | 已修好 |
| **P1** | 11 | 批量 `torch.svd` 奇异值丢掉 batch 维 | `nnscaler/graph/function/function.py` | 奇异值输出注解 `o2_shape` 保留前缀 `in_shape[:-2]` | 已修好 |
| **P1** | 12 | `cumsum` 不接收 `dtype` 参数 | `nnscaler/graph/function/function.py` | `CumSum` 签名与 `IRDimops` 构造补齐 `dtype=None` | 已修好 |
| **P2** | 20 | 读切分张量形状时先 `all_gather` 拼回整张量 | `nnscaler/graph/function/function.py` | 静态维的 `.shape` / `.size()` / `len(tensor)` 直接发射无张量输入的 `identity(logical_size)` | 已修好 |
| **P2** | 17 | profiler 缓存键遗漏关键字与非张量参数 | `nnscaler/profiler/database.py` | 缓存键纳入规范化位置参数与排序后的关键字参数，反序列化兼容旧格式 | 已修好 |
| **P2** | 18 | `maybe_shuffle` 测耗时对 bool/int 张量调 `randn` | `nnscaler/customized_ops/ring_attention/maybe_shuffle.py` | 仅浮点/复数张量用 `torch.randn`，其余类型用 `torch.zeros` | 已修好 |

---

## 三、分项修复详解（按紧急程度排序）

### 1. P0 级问题（静默错误、梯度丢失、存盘或分片损坏）

#### [#8] 例子里融合 grouped-GEMM 的 GPU 分支：本卡专家没分到 token 时梯度断开
- **根因**：`deepseek_moe_grouped_gemm` 与 `qwen3_5_moe_grouped_gemm` 在 `!local_mask.any()`（本 EP 卡没有命中的 token）时，GPU 快路径直接 `return hidden_states.new_zeros(...)`，切断了与 `hidden_states`、`routing_weights`、`gate_up_proj`、`down_proj` 的 autograd 边，导致该卡专家权重 `.grad` 为 `None`（而非全 0 张量），在分布式归约或优化器更新时造成梯度缺失或不一致。
- **修改位置**：
  - `examples/Deepseek/ops/moe_ops.py:217-247`
  - `examples/qwen3p5/ops/moe_ops.py:110-142`
- **具体修法**：
  - 在 GPU 分支和纯 PyTorch 参考分支的空本地路由分支统一构造零值梯度锚点：
    ```python
    zero_anchor = sum(
        tensor[:0].sum().to(hidden_states.dtype)
        for tensor in (hidden_states, routing_weights, gate_up_proj, down_proj)
    )
    return hidden_states.new_zeros(hidden_states.shape) + zero_anchor
    ```
  - 采用空切片 `tensor[:0].sum()` 而非全量 `(weight * 0.0).sum()`：既避免遍历数 GB 专家权重的额外开销，又避免权重中若存在 `Inf/NaN` 时因 `Inf * 0.0 = NaN` 污染输出。
- **新增回归**：`examples/qwen3p5/tests/test_ops_and_rewrites_parity.py`（覆盖 CPU 参考路径与模拟 CUDA 快路径下的零梯度保持）。

#### [#15] safetensors 去重时不看 `dtype`、`device`
- **根因**：`nnscaler/runtime/serialization.py` 保存张量时以 `(data_ptr(), shape, stride())` 作为去重键。所有 0 元素空张量的 `data_ptr()` 可能相同（如均为 `0`），导致不同 `dtype`（如 `int64` 与 `float32`）的空张量被误判成同一张量别名，读回后 `dtype` 错乱；同一块内存的不同 `dtype` 视图也会被错误合并。
- **修改位置**：`nnscaler/runtime/serialization.py:59-64`
- **具体修法**：将去重键扩展为 `(o.data_ptr(), o.shape, o.stride(), o.dtype, o.device)`；对 safetensors 不支持的跨 dtype 共享底层存储视图交由 safetensors 明确抛出 `RuntimeError`。
- **新增回归**：`tests/runtime/test_serialization.py`。

#### [#13] ZeRO-3 切参数时，最后一张卡的起点越界
- **根因**：`Reducer.build_buckets` 在 `zero=3` 切分参数时使用 `start = rank * chunk_size`、`end = min(param.numel(), (rank + 1) * chunk_size)`。当参数元素数较小且末尾 rank 完全没有有效元素时（例如 5 个元素切 4 张卡，`chunk_size = 2`，rank 3 的 `start = 6 > end = 5`），`numel_to_pad = chunk_size + end - start` 会少算，导致末尾 rank 分片长度小于 `chunk_size`，`all_gather` 时尺寸不匹配或越界。
- **修改位置**：`nnscaler/runtime/adapter/reducer.py:1212-1215`
- **具体修法**：将起点限制在参数总长度以内：
  ```python
  start = min(self._z3_rank * chunk_size, param.numel())
  ```
  使空分片满足 `start == end == param.numel()`，补齐后所有 rank 严格保持相同的 `chunk_size`。
- **新增回归**：`tests/runtime/test_reducer.py`（4 ranks × 多种非整除参数长度分片校验）及 Gloo 4 进程真机实测。

#### [#6] zigzag 重排后的张量被当成普通的按行切分
- **根因**：`wrap_maybe_shuffle` 按 Ring Attention 负载均衡将序列重排为首尾交错的 zigzag 顺序，但其输出在 RVD 中仍标注为普通序列维切分。若后续算子未先调用匹配的 `wrap_maybe_unshuffle` 就直接切换切分方式（例如复制到 `linear` 或直接作为模型输出 `all_gather`），适配器会按普通连续块拼接，行顺序变成 `[0, 1, 6, 7, 2, 3, 4, 5]` 而非 `[0..7]`。
- **修改位置**：`nnscaler/graph/gener/gen.py:104-143, 818`
- **具体修法**：
  - 在 `IRAdapterGener.gen_activation` 前增加 `_validate_zigzag_layouts(graph)` 数据流追踪：沿着保持同一序列切分与设备组的单输入/逐元素算子传播 zigzag 状态；
  - 只有遇到相同切分轴和相同设备组的 `wrap_maybe_unshuffle` 才解除 zigzag 标记；
  - 一旦在解除前发生跨布局重分布或直接作为图输出汇总，编译期立即抛出 `ValueError` 提示先插入 `wrap_maybe_unshuffle`。
- **新增回归**：`tests/graph/gener/test_layout_validation.py`。

#### [#5] `sum`、`mean`、`any`、`norm` 全维归约时丢掉 `keepdim=True`
- **根因**：`function.py` 中 `Sum`、`Mean`、`TorchAny`、`Norm` 在 `dim is None` 分支硬编码了标量输出注解 `['1']`，且未把 `keepdim=keepdim` 传给 `IRDimops`（或直接忽略了 `keepdim=True`），导致一维输入形状从 `(1,)` 变成 `()`，二维及以上输入在形状推导阶段直接报错。
- **修改位置**：`nnscaler/graph/function/function.py:1300-1410`
- **具体修法**：
  - `dim is None` 时读取 `keepdim`：若为真且输入秩 `ndim > 0`，输出注解设为 `['1'] * len(input.shape)`，否则为 `['1']`；
  - 将 `keepdim=keepdim` 完整传入生成的 `IRDimops`（`Norm` 在 `dim is None and keepdim` 时显式规范化为全轴元组以兼容旧签名）。
- **新增回归**：`tests/codegen/test_emit.py`。

---

### 2. P1 级问题（合法写法编译/运行崩溃、关键诊断缺失）

#### [#7] 不核对自定义算子 `fake_fn` 输出的 `requires_grad`
- **根因**：自定义算子注册 `fake_fn` 时经常用 `torch.empty_like(x)` 构造假输出，而 `empty_like` 不会继承 `requires_grad=True`。若替身漏标 `requires_grad=True` 且反向签名凑巧对上，多卡切分时会生成不带反向通信的前向原语，导致权重梯度静默变成 `None`。同时在 PyTorch 语义下，“有可微输入但浮点输出不可微”并非绝对非法（例如算子内部刻意 `detach` 或返回辅助统计量），不能粗暴报错或篡改用户返回值。
- **修改位置**：
  - `nnscaler/graph/parser/converter.py:33-72`
  - `docs/source/register_custom_op.md:173-179`
- **具体修法**：新增 `_checked_fake_fn(signature, fake_fn)` 包装器：当全局开启梯度、至少一个张量输入 `requires_grad=True`，但 `fake_fn` 返回的浮点/复数张量输出全部 `requires_grad=False` 时，发出一次性 `UserWarning` 明确指出算子签名并提示检查 `fake_fn` 的 `requires_grad` 设置；同步更新自定义算子注册文档。
- **新增回归**：`tests/graph/parser/test_register.py`、`tests/graph/tracer/test_ctxt_manager.py`。

#### [#19] 流水线配自定义策略时，分组漏掉了读样本元数据的算子
- **根因**：自定义 PAS 策略手工切分流水线段（`IRSegment`）时，若漏掉了顶层读取样本字典元数据的 `IRPyFunc`（如 `_operator.getitem`、`builtins.dict.get`），`SchedulePlan.apply` 过去不检查顶层残留的 `IRFwOperation`，直接生成的调度代码会引用未定义变量并在运行时报 `NameError`。
- **修改位置**：`nnscaler/graph/schedule/schedplan.py:514-522`
- **具体修法**：在 `SchedulePlan.apply` 构建流水线调度前检查顶层图节点，若仍存在未归入任何 `IRSegment` 的 `IRFwOperation`（排除权重归约器），立即抛出 `ValueError`，列出漏分算子的 `signature` 与 `cid`，指导策略作者将其归入对应 stage。
- **新增回归**：`tests/graph/schedule/test_interleaved_1f1b.py`。

#### [#14] `zero_grad(set_to_none=False)` 碰到空梯度崩溃
- **根因**：`build_optimizer` 注入的 `_patched_zero_grad` 在 `set_to_none=False` 分支直接对非 reducer 管理的普通参数调用 `p.grad.detach_()`，当首次反向前 `p.grad is None` 时触发 `AttributeError`。
- **修改位置**：`nnscaler/parallel.py:2029`
- **具体修法**：将 `else:` 改为 `elif p.grad is not None:`。
- **新增回归**：`tests/runtime/test_hybrid_optimizer.py`。

#### [#16] 懒加载时遍历列表、元组，拿到的是内部编号
- **根因**：`_LazyContainer.__iter__` 直接 `return iter(self.data)`。对于字典，`self.data` 的键本来就是字典键；但对于列表/元组，`self.data` 里存的是延迟加载句柄 `_Index`，直接迭代会泄漏内部 `_Index` 对象而非真实张量。
- **修改位置**：`nnscaler/runtime/serialization.py:136-138`
- **具体修法**：字典保持 `iter(self.data)`，列表/元组改为 `map(self._v, self.data)` 按需解引用。
- **新增回归**：`tests/runtime/test_serialization.py`（覆盖顶层与嵌套列表/元组迭代）。

#### [#1] `torch.softmax`、`Tensor.softmax` 被多传 `_stacklevel`
- **根因**：`Softmax` 算子定义对所有签名统一发射 `_stacklevel=_stacklevel`，但仅 `torch.nn.functional.softmax` 接收该参数，`torch.softmax` 与 `Tensor.softmax` 会报 `TypeError`。
- **修改位置**：`nnscaler/graph/function/function.py:1082-1086`
- **具体修法**：仅当 `signature == 'torch.nn.functional.softmax'` 时附带 `_stacklevel` 关键字参数。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#2] `torch.squeeze(x)` 被写成 `squeeze(x, dim=None)`
- **根因**：低版本/部分 PyTorch 接口下 `torch.squeeze(x, dim=None)` 不等价于 `torch.squeeze(x)`（报 `TypeError`/`RuntimeError`），且当所有维度均为 `1` 被全部挤掉变成 0 维标量时，`eoutput` 为空列表导致 `OpAnno` 编译失败。
- **修改位置**：`nnscaler/graph/function/function.py:1770-1773`
- **具体修法**：输出注解改用 `eoutput or ['1']`；当 `dim is None` 时不发射 `dim` 关键字参数。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#3] 常量 `nan` 没有导入
- **根因**：生成模块头部只写了 `from numpy import inf`，而算子参数中包含 `float('nan')` 时生成代码直接写出字面标识符 `nan`，运行时报 `NameError`。
- **修改位置**：`nnscaler/codegen/module/module.py:136`
- **具体修法**：头部导入改为 `from numpy import inf, nan`。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#4] numpy 标量常量被原样写成 `np.float64(...)`
- **根因**：NumPy 2.0 起标量的 `repr(np.float64(0.5))` 变为 `'np.float64(0.5)'`，而生成模块并未导入 `np`，直接发射 `repr` 会触发 `NameError: name 'np' is not defined`。
- **修改位置**：`nnscaler/codegen/emit.py:8, 56-57`
- **具体修法**：在 `_safe_repr_value` 中检测 `isinstance(val, np.generic)`，先通过 `val = val.item()` 转为 Python 原生标量再发射。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#9] `sum`、`norm`、`any` 有多个负数维时，先排序、后换算
- **根因**：当 `dim=(-1, -2)` 等包含多个负轴时，原实现直接对负整数做 `sorted(dims, reverse=True)`（顺序为 `-1, -2`），逐个 `eoutput.pop(dimidx)` 时每删一维列表变短，后续负轴相对新长度偏移错位，删错维度甚至触发越界 `ValueError`。`TorchAny` 还假设了 `dim` 只能是单个整数。
- **修改位置**：`nnscaler/graph/function/function.py:1316-1318, 1350-1352, 1370-1379`
- **具体修法**：`Norm`、`Sum`、`TorchAny` 统一先按原始 `len(input.shape)` 将所有负轴换算为非负轴 `d if d >= 0 else d + len(input.shape)`，再按从大到小逆序 `pop`。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#10] `torch.bitwise_not` 被映射成 `BitwiseOr`
- **根因**：`SignFx2Op` 映射表中 `__ttemplate('bitwise_not')` 误写成了二元算子 `function.BitwiseOr`。
- **修改位置**：`nnscaler/graph/parser/mapping.py:136`
- **具体修法**：修正为 `function.BitwiseNot`。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#11] 批量 `svd` 的奇异值丢了 batch 维
- **根因**：`SVD` 构造奇异值向量形状注解 `o2_shape` 时只写了 `[min_dim]`，漏掉了矩阵前方的 batch 维度 `in_shape[:-2]`，导致 3D 及以上批量 `torch.svd` 形状校验失败。
- **修改位置**：`nnscaler/graph/function/function.py:3462`
- **具体修法**：改为 `o2_shape = in_shape[:-2] + [f'{min_dim}^']`。
- **新增回归**：`tests/codegen/test_emit.py`。

#### [#12] `cumsum` 不收 `dtype`
- **根因**：`CumSum(tensor, dim, signature=None)` 未声明 `dtype=None` 参数，`torch.cumsum(x, dim=0, dtype=torch.float64)` 解析时报 `TypeError`。
- **修改位置**：`nnscaler/graph/function/function.py:1828-1835`
- **具体修法**：签名改为 `def CumSum(tensor, dim, *, dtype=None, signature = None):` 并透传 `dtype=dtype`（兼容位置或关键字传入）。
- **新增回归**：`tests/codegen/test_emit.py`。

---

### 3. P2 级问题（多余通信、性能剖析器健壮性）

#### [#20] 读一个切开的张量的形状时，先把整个张量拼回来
- **根因**：`GetAttr(tensor, 'shape')`、`Size(tensor, dim)`、`Len(tensor)` 原本生成以完整逻辑 `IRTensor` 为输入的 `IRPyFunc`。由于 `IRPyFunc` 要求输入是未切分的完整张量，只要某个中间激活在 TP/SP 下被切分，哪怕后续代码只是读取它的静态维度（例如 `x.shape[-1]`），适配器也会专门插入一次完整的 `all_gather` 把整张量拼回来。在 GLM / Qwen 等大模型并行配置中产生了约 **530 处** 纯读形状触发的多余 `all_gather`。
- **修改位置**：`nnscaler/graph/function/function.py:2512-2524, 2756-2785`
- **具体修法**：
  - 严格区分**静态维度**与**动态维度**（依赖 `tensor.dim_tracks` 的 `.is_constant`）：
  - 当所读维度均为编译期常量时（`Size` 指定静态维、全部维均为静态的 `Size`/`GetAttr(..., 'shape')`、第 0 维为静态的 `Len(tensor)`），直接发射**不带张量输入**的常量恒等节点：
    ```python
    IRPyFunc('nnscaler.runtime.function.identity', [logical_size], [val])
    ```
    既完全保留逻辑形状数值与 `value_track` 追踪，又彻底消除了对分布式张量本体的依赖与通信；
  - 若所查询的维度是动态维度（`not is_constant`），仍保留原运行时张量查询路径，不破坏动态 shape 语义。
- **新增回归**：`tests/graph/gener/test_layout_validation.py`，以及 `examples_audit.py --set full`（20 个大模型配置中读形状通信降为 **0**）。

#### [#17] profiler 的缓存键不含关键字参数
- **根因**：`ProfileDataBase._serialize` 仅序列化了算子名与张量输入的形状/类型，丢弃了非张量位置参数与 `kwargs`（例如 `softmax(x, dim=0)` 与 `softmax(x, dim=1)` 共用同一缓存键）。
- **修改位置**：`nnscaler/profiler/database.py:413-475`
- **具体修法**：序列化时递归规范化非张量位置参数与排序后的关键字参数（支持混合类型字典键稳定排序 `key=lambda item: repr(item[0])`）拼入缓存键尾部；`_deserialize` 使用切片 `[:3]` 保持对已有历史缓存条目的向后反序列化兼容。
- **新增回归**：`tests/profiler/test_op_profile.py`。

#### [#18] `maybe_shuffle` 测耗时造输入时，对 bool、整数张量也用 `randn`
- **根因**：`maybe_shuffle.py` 注册的 `input_gen_fn` 对所有张量一律调用 `torch.randn(..., dtype=t.dtype)`，遇到 `bool` 或 `int64` 输入（如 mask / position_ids）时直接抛 `RuntimeError: "normal_kernel_cuda" not implemented for 'Bool'/'Long'`。
- **修改位置**：`nnscaler/customized_ops/ring_attention/maybe_shuffle.py:105-107`
- **具体修法**：判断 `t.dtype.is_floating_point or t.dtype.is_complex`，是则用 `torch.randn`，否则用 `torch.zeros`。
- **新增回归**：`tests/graph/gener/test_layout_validation.py`。

---

## 四、修改与新增文件清单

### 框架与示例源码（15 个文件）
- `nnscaler/graph/function/function.py`（#1, #2, #5, #9, #11, #12, #20）
- `nnscaler/graph/parser/mapping.py`（#10）
- `nnscaler/graph/parser/converter.py`（#7）
- `nnscaler/graph/gener/gen.py`（#6）
- `nnscaler/graph/schedule/schedplan.py`（#19）
- `nnscaler/codegen/module/module.py`（#3）
- `nnscaler/codegen/emit.py`（#4）
- `nnscaler/runtime/adapter/reducer.py`（#13）
- `nnscaler/runtime/serialization.py`（#15, #16）
- `nnscaler/parallel.py`（#14）
- `nnscaler/profiler/database.py`（#17）
- `nnscaler/customized_ops/ring_attention/maybe_shuffle.py`（#18）
- `examples/Deepseek/ops/moe_ops.py`（#8）
- `examples/qwen3p5/ops/moe_ops.py`（#8）
- `docs/source/register_custom_op.md`（#7 文档说明）

### 新增与扩充回归测试（10 个文件）
- `tests/graph/gener/test_layout_validation.py`（新增：#6, #18, #20）
- `tests/codegen/test_emit.py`（#1, #2, #3, #4, #5, #9, #10, #11, #12）
- `tests/graph/parser/test_register.py`（#7）
- `tests/graph/tracer/test_ctxt_manager.py`（#7）
- `tests/graph/schedule/test_interleaved_1f1b.py`（#19）
- `tests/profiler/test_op_profile.py`（#17）
- `tests/runtime/test_hybrid_optimizer.py`（#14）
- `tests/runtime/test_reducer.py`（#13）
- `tests/runtime/test_serialization.py`（#15, #16）
- `examples/qwen3p5/tests/test_ops_and_rewrites_parity.py`（#8）

---

## 五、验证结果与复跑命令

1. **20 项已知问题自测套件（`nnscaler_known_issues`）**：
   - 单进程 14 项（`1–5, 8–12, 15–18`）：**14 / 14 已修好**
   - Gloo 多进程 6 项（`6, 7, 13, 14, 19, 20`）：**6 / 6 已修好**
   - 合计：**20 / 20 已修好（还在 0，没跑成 0）**
2. **四模型全量静态编译与通信审计（`examples_audit.py --set full`）**：
   - 覆盖 Qwen3.5 / DeepSeek-V3.2 / GLM5-744B-DSA / Kimi-K2.5 共 **20 / 20 个并行配置全部“没问题”**，读形状多余 `all_gather` 为 **0**。
3. **单元回归与生成代码训练回归**：
   - 核心框架单测：**400+ passed**
   - 四模型及线性注意力算子对齐：**123 passed**
   - 四模型生成代码 CPU 多步训练（`test_micro_generated_training`）：**17 passed**

### 一键复测命令（在 `conda activate nnscaler` 环境下）

```bash
# 1. 跑全部 20 条已知问题检查
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python nnscaler_known_issues/run_checks.py

# 2. 用 pytest 入口验证（KNOWN_OPEN 已清空，20 条全绿即通过）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest nnscaler_known_issues/test_known_issues.py -v

# 3. 跑四模型并行编译与生成代码审计（快档 9 配置 / 全量 20 配置）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python nnscaler_known_issues/examples_audit.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python nnscaler_known_issues/examples_audit.py --set full
```
