# nnhunt assertions

615 assertions: 336 violated, 263 held, 16 inconclusive. Grouped by the first file of the target. `A<n>` matches the comment in the code and `id` in [`assertions.jsonl`](assertions.jsonl). See [README.md](README.md) for what the fields mean.

## nnscaler/algorithm/ops/dimops.py

<a id="a12"></a>**A12** · held · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:modify` (`modify`)

> When a split identifier has the same name as a kwarg, that kwarg is divided by num.

Notes: The grouped ConvTranspose split emits groups=1. This is name-based and implicit; an accidental collision with an auto-generated letter identifier would be a bug.

<a id="a95"></a>**A95** · violated · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.infer.modify` (`modify`)

> modify() only divides kwargs that are integer lengths of the split identifier

Notes: float kwarg b=2.0 divided to 1.0 (c2); docs only describe same-named integer args

<a id="a111"></a>**A111** · violated · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.instantiate` (`instantiate`)

> An input annotated with the wildcard ': /' is never grad-reduced, whatever rule partitions the op.

Notes: Holds for the default rule (c5a), fails for a user TransformRule (c5b).

<a id="a130"></a>**A130** · violated · code_reading · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.satisfy/infer` (`satisfy`, `infer`)

> satisfy and infer select the same TransformRule for a given (idx, dim)

Notes: satisfy compares splits[idx] == D(dim) exactly; infer uses membership with negative-dim normalisation, so rules with D(-1) or multi-dim D fall back to the default validity check in satisfy (rejection-only effect, no numeric impact found)

<a id="a150"></a>**A150** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.partition / algorithm/ops/dimops.py` (`partition`)

> A partitioned op that writes its input in place must not be fed a chunk view of a tensor that other consumers hold replicated

Notes: No check for inplace kwargs or for in-place signatures (fill_, masked_fill_); pas_tp and OpPlan partition them freely

<a id="a245"></a>**A245** · violated · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.infer` (`infer`)

> The modifier only rewrites kwargs that give the length of a hidden or output-only identifier

Notes: It rewrites any kwarg with the same name, including identifiers made up by '*' expansion (c2/c3/c8)

<a id="a246"></a>**A246** · held · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.instantiate` (`instantiate`)

> A dynamic IRObject hidden-dim kwarg is emitted as a runtime exact_div of the runtime value, not the traced value

Notes: Seen in the generated code, also nested; losses match for batches 8/12/16/24

<a id="a487"></a>**A487** · held · direct_e2e · target `nnscaler/algorithm/ops/dimops.py:DimSplitEinops.infer.modify` (`modify`)

> Each sub-node's identifier kwarg is runtime exact_div(original, num), and nested partitions compose

Notes: c4 gencode

## nnscaler/autodist/descs.py

<a id="a98"></a>**A98** · violated · direct_e2e · target `nnscaler/autodist/descs.py:PartitionConstraint.from_yaml` (`from_yaml`)

> docs/source/partition_constraints_guide.md says parent_module is optional; from_yaml indexes content['parent_module'] directly, and _load_partition_constraints catches the KeyError and silently drops ALL constraints

Notes: Only a logged exception; the plan is still valid. Not a numeric bug (doc/behaviour mismatch)

## nnscaler/autodist/model_graph.py

<a id="a100"></a>**A100** · inconclusive · code_reading · target `nnscaler/autodist/model_graph.py:IntervalInfo.equivalent` (`equivalent`)

> Intervals grouped as isomorphic contain the same op sequence

Notes: The check only compares length, fw_span and memory, not the op types; shift_plan remaps the desc by a cid offset. Not exercised (needs the GPU pipeline path)

<a id="a505"></a>**A505** · violated · code_reading · target `nnscaler/autodist/model_graph.py:IntervalInfo.equivalent` (`equivalent`)

> Equivalent intervals contain the same operators (TODO in code); only length, fw_span and memory are compared.

Notes: nothing checks op order or cid contiguity

## nnscaler/autodist/pipeline_solver.py

<a id="a99"></a>**A99** · violated · direct_e2e · target `nnscaler/autodist/pipeline_solver.py:_compute_tp_info` (`_compute_tp_info`)

> The user's parallel_profile=False is respected in pipeline search

Notes: It is forced to True for stage_num==1 (intentional per the comment); matters only for CPU testing

<a id="a504"></a>**A504** · violated · direct_e2e · target `nnscaler/autodist/pipeline_solver.py:_compute_tp_info.shift_plan` (`shift_plan`)

> For intervals grouped as equivalent, op j of the iso interval has cid = cid(op j of the first interval) + (cid(iso_start) - cid(start)).

Notes: constant_folding folds h.size(0) after it has taken a cid (probe printed cids 7,9,10,... for block c), so the layouts differ

## nnscaler/cli/scale_unit_parallelism.py

<a id="a434"></a>**A434** · violated · disposable_script · target `nnscaler/cli/scale_unit_parallelism.py:dp_scale_unit_param_config` (`dp_scale_unit_param_config`)

> With the documented pattern every parameter's gradient has the same scale relative to the single-device reference

Notes: held for num_scale_units=1; violated (slow 0.5x) for num_scale_units=2

## nnscaler/cli/serialization.py

<a id="a549"></a>**A549** · violated · disposable_script · target `nnscaler/cli/serialization.py:copy_for_rank` (`copy_for_rank`)

> checkpoint last/ contains only files of the most recent checkpoint

Notes: rank files of ranks that no longer exist stay as symlinks to the old checkpoint

## nnscaler/cli/trainer.py

<a id="a533"></a>**A533** · violated · disposable_script · target `nnscaler/cli/trainer.py:Trainer._train_epoch` (`_train_epoch`)

> Every epoch yields exactly _steps_in_epoch(epoch) steps (derived from len(dataloader)), so finished_train_steps == _epoch_start_step(epoch) at each fresh epoch start

Notes: Fails for an IterableDataset with num_workers>1, where len() is PyTorch's estimate. It is the basis of both the scw LR gate and the upstream resume_from_idx skip.

<a id="a535"></a>**A535** · held · code_reading · target `nnscaler/cli/trainer.py:Trainer._try_resume_rng_states` (`_try_resume_rng_states`)

> Resumed RNG states are applied once (cleared after use), not at every epoch's iterator creation

Notes: rng_states_from_resume is set to None after use

<a id="a541"></a>**A541** · held · code_reading · target `nnscaler/cli/trainer.py:Trainer._fix_batches` (`_fix_batches`)

> With the default DistributedSampler, all ranks get the same number of batches, so dummy flags are identical across ranks

Notes: DistributedSampler pads or drops to equal lengths. Per-rank differences need an IterableDataset (supported by create_dataloader) or a custom dataset_sampler.

<a id="a548"></a>**A548** · held · disposable_script · target `nnscaler/cli/trainer.py:_global_batch_iterator` (`_global_batch_iterator`)

> With a fixed global_batch_size, n_skip_micro after a dp-degree change covers exactly the samples consumed before the checkpoint

Notes: ws_resume.py gbs mode

<a id="a562"></a>**A562** · violated · direct_e2e · target `nnscaler/cli/trainer.py:_save_checkpoint` (`_save_checkpoint`)

> After any save, last/ holds exactly world_size rank files of one checkpoint (docs: 'a folder with as many files as the world size').

Notes: After a shrink, last/1.ckpt still links to the earlier job's step-6 directory.

<a id="a566"></a>**A566** · violated · direct_e2e · target `nnscaler/cli/trainer.py:_merge_checkpoint` (`_merge_checkpoint`)

> Rank files from different steps are rejected.

Notes: Only the model config and lr_scheduler state are compared. Without an LR scheduler, files from step 6 and step 8 are merged silently.

## nnscaler/codegen/emit.py

<a id="a220"></a>**A220** · violated · disposable_script · target `nnscaler/codegen/emit.py:FuncEmission.emit_fnode` (`emit_fnode`)

> Attribute tensors in kwargs are rendered with prefix_attr (self.).

Notes: kwargs_dict calls _safe_str_dict(kwargs) without prefix_attr, so the output is pos_weight_35 instead of self.pos_weight_35.

<a id="a316"></a>**A316** · held · code_reading · target `nnscaler/codegen/emit.py:FuncEmission.emit_fnode` (`emit_fnode`)

> Tensor kwargs are emitted by bare local name {name}_{tid}, without the self. attribute prefix

Notes: kwargs_dict -> _safe_str_dict ignores prefix_attr, so any buffer or param kwarg is a NameError (already reported)

<a id="a320"></a>**A320** · violated · direct_e2e · target `nnscaler/codegen/emit.py:emit_adapter` (`emit_adapter`)

> A custom autograd adapter with several local inputs is called with unpacked arguments matching its forward signature

Notes: tuple_name(inputs) is passed as one argument (c7); backward also returns a single grad

<a id="a324"></a>**A324** · violated · direct_e2e · target `nnscaler/codegen/emit.py:emit_adapter` (`emit_adapter`)

> A custom autograd adapter call passes one positional argument per adapter input

Notes: tuple_name used for >1 input -> Adapter.apply(su, (a, b))

<a id="a327"></a>**A327** · violated · direct_e2e · target `nnscaler/codegen/emit.py:get_backward_callsite_io_tensors` (`get_backward_callsite_io_tensors`)

> The segment holding the loss gets the loss in output_tensors for backward

Notes: c7/c8: backward(seg, ..., (), (None,)); Executor.backward returns early with no output tensors

<a id="a335"></a>**A335** · violated · direct_e2e · target `nnscaler/codegen/emit.py:get_backward_callsite_io_tensors` (`get_backward_callsite_io_tensors`)

> Every forward output whose grad is a backward input appears in output_tensors (grads of distinct outputs are distinct)

Notes: Value pieces xscale_32 and xscale_33 share one grad; only xscale_33 is emitted in the segment94 backward call (a1 gencode0)

<a id="a347"></a>**A347** · inconclusive · code_reading · target `nnscaler/codegen/emit.py:get_backward_callsite_io_tensors` (`get_backward_callsite_io_tensors`)

> No accepted flat-graph plan puts two same-grad value pieces in one segment's outputs with a live downstream segment

Notes: The only route found (un-rewired loss output adapter) always leaves the Accum segment without outputs, or crashes earlier

<a id="a437"></a>**A437** · violated · direct_e2e · target `nnscaler/codegen/emit.py:resolve_prim_shape_expr` (`resolve_prim_shape_expr`)

> The receiver shape computed from sym_expr equals the runtime shape of the moved tensor

Notes: follows from the wrong sym_expr above

<a id="a442"></a>**A442** · held · direct_e2e · target `nnscaler/codegen/emit.py:resolve_prim_shape_expr` (`resolve_prim_shape_expr`)

> The move shape for an intersection chunk equals runtime_full // (traced_full / traced_chunk)

Notes: (_data_x_shape[0] // 6) for a [4:6] of 12 intersection; runtime results match the reference

<a id="a496"></a>**A496** · held · direct_e2e · target `nnscaler/codegen/emit.py:emit_adapter` (`emit_adapter`)

> A pending async prim output is waited before any later prim in the same adapter consumes it, so a producer-side all_gather followed by move has no window

Notes: seen in the c1/c2 gencode

<a id="a499"></a>**A499** · violated · direct_e2e · target `nnscaler/codegen/emit.py:_safe_repr_value` (`_safe_repr_value`)

> Every literal returned by _safe_repr_value is a valid Python expression in the generated module's namespace

Notes: float nan -> 'nan' not defined (inf works via from numpy import inf)

<a id="a506"></a>**A506** · violated · disposable_script · target `nnscaler/codegen/emit.py:CodeEmission.complex_name` (`complex_name`)

> Every graph output rendered into a 'return' statement evaluates in the gencode namespace to a value equal to (and of the same type as) the traced output

Notes: top-level str and torch.device constants are emitted via str(); constants nested in tuples/dicts are fine because container str() uses repr

<a id="a507"></a>**A507** · violated · disposable_script · target `nnscaler/codegen/emit.py:_safe_repr_value` (`_safe_repr_value`)

> Every non-IR value accepted by the isinstance whitelist has a repr that is a valid literal in the gencode namespace

Notes: IntEnum -> SyntaxError (same root cause as the known np.float64 / nan findings)

<a id="a611"></a>**A611** · violated · direct_e2e · target `nnscaler/codegen/emit.py:_safe_repr_value` (`_safe_repr_value`)

> repr() of every whitelisted constant evaluates back to the same value in the gencode namespace

Notes: nan and np.float64 (numpy 2) break; inf, -0.0, large floats, dtype hold

## nnscaler/codegen/frontend_mapping.py

<a id="a231"></a>**A231** · violated · direct_e2e · target `nnscaler/codegen/frontend_mapping.py:emit_common` (`emit_common`)

> The emitted call f(*inputs, **kwargs) binds every argument to the same parameter as the user's original call

Notes: Keyword-only params get emitted positionally; for autograd apply, the extra positional args get emitted as kwargs

## nnscaler/codegen/lifecycle.py

<a id="a42"></a>**A42** · inconclusive · code_reading · target `nnscaler/codegen/lifecycle.py:LifeCycle.__init__` (`__init__`)

> Lifetimes only follow node.inputs(), not kwargs (FIXME in code); correctness relies on every tensor argument being an op input.

Notes: fixall fixes known 11 op by op (clamp, masked_fill, cross_entropy), not in LifeCycle; other ops with tensor kwargs would be variants of 11, not tested.

<a id="a160"></a>**A160** · violated · direct_e2e · target `nnscaler/codegen/lifecycle.py:LifeCycle` (`LifeCycle`)

> Every IRTensor that a node reads, kwargs included, stays alive until that node runs.

Notes: Only node.inputs() is tracked (FIXME line 52). 15 ops crash with UnboundLocalError.

<a id="a165"></a>**A165** · held · direct_e2e · target `nnscaler/codegen/lifecycle.py:LifeCycle._is_releasable_output` (`_is_releasable_output`)

> identity/multiref/IdentityPrim outputs are never released, so pass-through stage outputs that alias inputs are kept

Notes: fn identity outputs absent from release_storage calls in gencode

<a id="a208"></a>**A208** · violated · direct_e2e · target `nnscaler/codegen/lifecycle.py` (not placed in the code)

> Every tensor a node reads is in node.inputs(), so it stays alive until the node runs

Notes: a tensor kwarg of a generic IRPyFunc (dict(h=t)) is deleted before use

<a id="a221"></a>**A221** · violated · direct_e2e · target `nnscaler/codegen/lifecycle.py:LifeCycle` (`LifeCycle`)

> A tensor is not deleted before its last reading statement.

Notes: Kwarg-only reads are not counted (c2, c7, c8).

<a id="a239"></a>**A239** · violated · direct_e2e · target `nnscaler/codegen/lifecycle.py:LifeCycle.__init__` (`__init__`)

> Every IRTensor an emitted op reads is in node.inputs(), so its lifetime covers that op

Notes: When a mapped op stores a tensor scalar in kwargs, the tensor is deleted before the op reads it (UnboundLocalError)

<a id="a303"></a>**A303** · held · code_reading · target `nnscaler/codegen/lifecycle.py:LifeCycle.__init__` (`__init__`)

> release_storage is emitted only for stage outputs whose every forward consumer after production is a pure send and which are not graph outputs

Notes: Gencode shows release only after move / chunk+move adapters; passthrough (identity/multiref) outputs are excluded

<a id="a407"></a>**A407** · held · code_reading · target `nnscaler/codegen/lifecycle.py:LifeCycle` (`LifeCycle`)

> Outputs produced by identity/multiref fan-outs are never passed to release_storage

Notes: c2 gencode: multiref'd tanh output goes through identity and is not released

<a id="a483"></a>**A483** · held · code_reading · target `nnscaler/codegen/lifecycle.py` (not placed in the code)

> release_storage never targets multiref/identity fan-out outputs or graph outputs.

Notes: _is_releasable_output + graph_outputs/kept_locally filters

<a id="a489"></a>**A489** · held · code_reading · target `nnscaler/codegen/lifecycle.py:LifeCycle` (`LifeCycle`)

> IRObjects referenced only inside IRExpr kwargs are not released before their use

Notes: is_activation only covers IRSubTensor, so IRObjects are never deleted

<a id="a500"></a>**A500** · violated · direct_e2e · target `nnscaler/codegen/lifecycle.py` (not placed in the code)

> A tensor referenced only through node.kwargs stays alive until the kwarg consumer runs

Notes: already known (campaign finding on lifecycle/kwargs); also with multiref substituted kwargs in recompute

<a id="a526"></a>**A526** · held · code_reading · target `nnscaler/codegen/lifecycle.py:LifeCycle / module.py:emit_segment` (`LifeCycle`)

> The 'del' emitted after a recompute group never names attribute tensors (lifetime only tracks non-attr IRSubTensors).

Notes: is_activation filters is_attr() tensors out of the lifetime.

## nnscaler/codegen/module/autograd.py

<a id="a247"></a>**A247** · violated · direct_e2e · target `nnscaler/codegen/module/autograd.py:AutogradAdapterCodeGen.gen` (`gen`)

> An adapter autograd.Function's backward takes one grad per forward output

Notes: The forward returns the pass-through full tensor for a no-grad consumer, but backward only takes the shard grad (c7)

<a id="a250"></a>**A250** · violated · direct_e2e · target `nnscaler/codegen/module/autograd.py:AutogradAdapterCodeGen.gen` (`gen`)

> len(badapter.inputs()) on a device equals the number of fadapter.outputs() on that device

Notes: Violated when a consumer without a mirror (IRPyFunc or a partitioned comparison op) reads a different sub-tensor. It always shows up as a TypeError, never silently.

<a id="a325"></a>**A325** · violated · direct_e2e · target `nnscaler/codegen/module/autograd.py:AutogradAdapterCodeGen.gen` (`gen`)

> backward returns len(extra_args)+len(fadapter.inputs()) grads

Notes: c7: returns 'None, g' for 2 tensor inputs

## nnscaler/codegen/module/module.py

<a id="a32"></a>**A32** · violated · direct_e2e · target `nnscaler/parallel.py:_gencode / codegen/module/module.py:ModuleCodeGen.add_scale_reducers` (`_gencode`, `add_scale_reducers`)

> Every per-nmicros execution plan of a multi-scheduler module contains the same weight reducers (intra-graph and scale-unit).

Notes: scale-unit reducers only in repr_execplan = first(execplan.values()); _train_step_4 in gencode0.py has no reducer call when pipeline_nmicros=[2,4].

<a id="a41"></a>**A41** · held · code_reading · target `nnscaler/codegen/module/module.py:ModuleCodeGen.emit_segment` (`emit_segment`)

> After an RC group, only region inputs with lifetime < line of the last region node are deleted; inputs whose last use is the last region node are never deleted in the outer scope (memory only, not correctness).

Notes: releasable_after_line uses strict '<', so such inputs live until the segment returns; no correctness impact.

<a id="a48"></a>**A48** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen.add_scale_reducers` (`add_scale_reducers`)

> All weights put into one DP rest-reducer have the same replication count across the scale unit (assumed by gnorm's per-seq nreplicas).

Notes: Only the split full-shape vs partitioned is made; a partition replicated inside the unit is mixed with unique partitions (c1/c2/c6).

<a id="a58"></a>**A58** · held · direct_e2e · target `nnscaler/codegen/module/module.py:emit_segment` (`emit_segment`)

> Adapters produced inside a recompute group are emitted inside the same recompute function

Notes: rc_fbw_tp gencode shows alltoall/allgather/allreduce inside def recompute

<a id="a74"></a>**A74** · held · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen.gen` (`gen`)

> The deduplicated node sequence of repr_execplan has every segment/adapter/reducer that any other plan's schedule code calls

Notes: from_schedplan wraps the same graph cells in ExeReuseCell; no AttributeError in any non-first plan

<a id="a75"></a>**A75** · held · code_reading · target `nnscaler/codegen/module/module.py:init_reducer` (`init_reducer`)

> The bucket order from param_first_used_pos is the same for every nmicros

Notes: first appearance of forward segments per device does not depend on nmicros for predefined schedulers

<a id="a77"></a>**A77** · inconclusive · code_reading · target `nnscaler/codegen/module/module.py:ModuleCodeGen.gen` (`gen`)

> use_multi_streams / cuda_sync_required from repr_execplan hold for all plans

Notes: true for predefined schedulers (default StreamConfig). A custom scheduler whose StreamConfig differs per nmicros would get the first plan's class flags (GPU only, not tested)

<a id="a78"></a>**A78** · held · direct_e2e · target `nnscaler/codegen/module/module.py:add_scale_reducers` (`add_scale_reducers`)

> The known multi-sched DP bug needs parameters that are outside graph reducers

Notes: dp_allred is OK on main

<a id="a82"></a>**A82** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen.init_reducer` (`init_reducer`)

> All ranks of one reducer call add_param with the same parameters in the same order (same flat buffer layout)

Notes: param_first_used_pos is per-device; differs across stages

<a id="a113"></a>**A113** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_recompute` (`_emit_recompute`)

> The backward replay of a recompute group sees the same input values as its forward execution.

Notes: Attributes are excluded from the checkpoint inputs (inputs = [t for t in inputs if not t.is_attr()]) and read live as self.<buffer>; a later in-place buffer write in the same forward (or a later microbatch's forward under 1f1b) changes them.

<a id="a116"></a>**A116** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:emit_segment` (`emit_segment`)

> Every rank taking part in a differentiable collective adapter that sits inside a recompute checkpoint replays that collective in backward exactly when the other participating ranks do.

Notes: Violated when graph.recompute covers a per-device subset of partitioned sub-nodes (c1_subset). Holds when the group is the same on every device (c2_control_all).

<a id="a122"></a>**A122** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:init_reducer` (`init_reducer`)

> All ranks of one Reducer call add_param in the same order (the bucket layout must be identical across ranks).

Notes: param_first_used_pos is computed from the per-device execution sequence

<a id="a123"></a>**A123** · held · code_reading · target `nnscaler/codegen/module/module.py:add_scale_reducers` (`add_scale_reducers`)

> DP peers of one plan device run identical code, so the order of their add_scale_reducers reducer params is identical.

Notes: rest params are collected per plan device; scale() maps them to DP ranks that share the same sequence

<a id="a128"></a>**A128** · held · direct_e2e · target `codegen/module/module.py emit order` (not placed in the code)

> Adapters for a consumer of an in-place-updated attribute are emitted after the update (program order is kept)

Notes: c2_col

<a id="a138"></a>**A138** · held · code_reading · target `nnscaler/codegen/module/module.py:get_comm_groups` (`get_comm_groups`)

> Every process group that wrap_batchnorm2d_func asks for at runtime has been created on all ranks by init_groups.

Notes: Batch groups are WORLD. DP groups per plan device are pre-created.

<a id="a147"></a>**A147** · held · disposable_script · target `nnscaler/codegen/module/module.py` (not placed in the code)

> is_inactive_rank is True exactly on plan ranks >= k of every scale unit

Notes: checked in all 23 configs

<a id="a166"></a>**A166** · violated · direct_e2e · target `nnscaler/codegen/module/module.py` (not placed in the code)

> Every function the generated code references through an IRPyFunc signature is resolvable in the generated module's namespace

Notes: 'math.sqrt' / 'math.ceil' are emitted, but math is not imported

<a id="a184"></a>**A184** · violated · disposable_script · target `nnscaler/codegen/module/module.py:ModuleCodeGen.__init__` (`__init__`)

> Every leading module name of an emitted IRPyFunc signature is imported by the gencode

Notes: math is an autowrap leaf module (wrap_utils.default_autowrap_modules) but is not imported; operator -> _operator is fine

<a id="a201"></a>**A201** · held · direct_e2e · target `nnscaler/codegen/module/module.py:init_reducer` (`init_reducer`)

> When both ranks use the reducer params in the same first-use order, add_param order (bucket layout) is identical across ranks.

Notes: gencode0/1 of s1 both add a.w, a.b, b.w, b.b; use_zero=0/1 controls OK.

<a id="a261"></a>**A261** · held · direct_e2e · target `nnscaler/codegen/module/module.py:emit_segment` (`emit_segment`)

> Nodes of a recompute group are emitted in graph order, and a dead in-place node on a view stays before the base's reader, inside or right after the checkpoint

Notes: Checked in the generated gencode of c1/c1_write/c1_view/p3_zb (fixall)

<a id="a273"></a>**A273** · held · direct_e2e · target `nnscaler/codegen/module/module.py:_init_attributes + load_merged_state_dict` (`_init_attributes`)

> Two sub-tensor attributes of one buffer on the same rank are both initialised and reloaded from a merged checkpoint.

Notes: c5 OK with lifecycle merged.

<a id="a275"></a>**A275** · held · direct_e2e · target `nnscaler/codegen/module/module.py:_get_param_first_used_pos` (`_get_param_first_used_pos`)

> num_segments only counts segments whose use of the param produces a gradient (detach / no_grad uses excluded)

Notes: zb_detach / zb_nograd gencode: add_param without num_segments

<a id="a276"></a>**A276** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_get_param_first_used_pos` (`_get_param_first_used_pos`)

> An IR param use counted as gradient-producing is reached by runtime autograd from the segment outputs

Notes: violated on main/scw for a use feeding only a comparison (known-fixed in fixall)

<a id="a313"></a>**A313** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_recompute` (`_emit_recompute`)

> The module state a recompute region reads at replay time equals its value at the original forward.

Notes: Buffers are read live inside the closure. Under a pipeline schedule (1f1b non-last stage, zero_bubble W on any stage), F(m+1) runs before the replay of m.

<a id="a343"></a>**A343** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_nodes` (`_emit_nodes`)

> Under ZeRO-3 the output of a param-reading op never aliases the parameter object, so postevict_param after the op cannot change the output

Notes: Tensor.to / contiguous return self

<a id="a348"></a>**A348** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_nodes` (`_emit_nodes`)

> The output of an op with param inputs never aliases the parameter object, so rebinding param.data after the op leaves the output unchanged

Notes: to/type_as/contiguous/flatten and others return the param itself; b_scalar_alpha silently uses the shard

<a id="a356"></a>**A356** · violated · code_reading · target `nnscaler/codegen/module/module.py:_emit_nodes` (`_emit_nodes`)

> The 'order' passed to backward_prefetch_param / backward_postevict_param is monotone over the segment

Notes: node_idx comes from enumerate(group) per recompute/offload/plain group. No wrong value seen on CPU (r2 OK), because the autograd engine keeps strict reverse sequence order.

<a id="a457"></a>**A457** · held · code_reading · target `nnscaler/codegen/module/module.py:get_comm_groups` (`get_comm_groups`)

> All reducer, ZeRO sub/cross, adapter and singleton groups used at runtime by a generated module are created up front on every rank in init_groups.

Notes: Probe also showed groups ['1111','1000','0100','0010','0001'] on every rank after parallelize (dp, 4 ranks).

<a id="a469"></a>**A469** · held · code_reading · target `nnscaler/codegen/module/module.py:get_comm_groups` (`get_comm_groups`)

> Every non-WORLD group that wrap_batchnorm2d_func requests at runtime is in comm_groups.

Notes: Batch groups are WORLD; DP groups per plan device are pre-created.

<a id="a495"></a>**A495** · held · code_reading · target `nnscaler/codegen/module/module.py` (not placed in the code)

> Only top-level (inter-segment) adapters get async_op=True; adapters inside a segment are synchronous

Notes: emit_segment passes async_op=False

<a id="a501"></a>**A501** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen.init_code` (not placed in the code)

> Generated module header imports every name that _safe_repr_value may emit for scalar literals

Notes: only 'from numpy import inf'; nan and np.<dtype>(...) are missing

<a id="a513"></a>**A513** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_recompute` (`_emit_recompute`)

> Every value read by def recompute is either an explicit checkpoint input or immutable until backward.

Notes: attrs (incl. in-place-rewritten buffer outputs mapped back to self.<buf>) are filtered from inputs and read live.

<a id="a517"></a>**A517** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_recompute` (`_emit_recompute`)

> A recompute run emitted for a device has at least one output

Notes: An adapter inherits the recompute id of the previous node; on a device where the run holds only a send/identity it has no outputs

<a id="a527"></a>**A527** · held · direct_e2e · target `nnscaler/codegen/module/module.py:_emit_recompute` (`_emit_recompute`)

> A recompute group whose inputs are all attributes is emitted as a valid zero-argument checkpoint.

Notes: fixall gencode emits 'def recompute():' and runs.

<a id="a553"></a>**A553** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen` (`ModuleCodeGen`)

> Every module referenced by an emitted IRPyFunc signature is imported in the generated code

Notes: math.ceil / math.prod are emitted without import math

<a id="a596"></a>**A596** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen` (`ModuleCodeGen`)

> Every module referenced by an emitted IRPyFunc signature is imported in the generated file

Notes: math.prod is emitted with no import math

<a id="a610"></a>**A610** · violated · direct_e2e · target `nnscaler/codegen/module/module.py:ModuleCodeGen.__init__` (`__init__`)

> Every module prefix of an emitted IRPyFunc signature (math., numpy.) is imported in the generated module

Notes: math.* signatures kept by function.py Sqrt/Exp/Log and autowrapped math.ceil are not imported

## nnscaler/codegen/schedule/schedule.py

<a id="a274"></a>**A274** · held · direct_e2e · target `nnscaler/codegen/schedule/schedule.py:_gen` (`_gen`)

> Per local segment exactly one backward ExeReuseCell (its last W) runs with skip_reducer=False, so each param fires num_segments counted hooks per step

Notes: checked in generated schedule code of zb_async / zb_tp_z1

<a id="a281"></a>**A281** · held · direct_e2e · target `nnscaler/codegen/schedule/schedule.py:_infer_step` (not placed in the code)

> infer_step keeps the per-stage microbatch order of the training forward.

Notes: lm_ng_1f1b_infer OK

<a id="a336"></a>**A336** · violated · direct_e2e · target `nnscaler/codegen/schedule/schedule.py + runtime/executor.py:fexecute` (`fexecute`)

> A forward segment whose backward is emitted is fexecute'd with requires_grad=True

Notes: segment96 (the dead fused Accum, no outputs) runs with requires_grad=False, but its backward is still called, giving KeyError

<a id="a371"></a>**A371** · violated · disposable_script · target `nnscaler/codegen/schedule/schedule.py:ScheduleCodeGen backward emission` (`ScheduleCodeGen`)

> In end2end mode, every output_grad passed to executor.backward is None (loss) or assigned earlier in _train_step

Notes: Only is_loss() grads are replaced by None; the grads of aux graph outputs that require grad are emitted as g<name> and never assigned

<a id="a395"></a>**A395** · violated · disposable_script · target `nnscaler/codegen/schedule/schedule.py:ScheduleCodeGen._gen (pipeline backward)` (`_gen`)

> In a pipeline schedule every output grad passed to executor.backward is None (loss) or produced by a recv adapter earlier in _train_step

Notes: Under legacy pas_pp the grad of a returned activation that requires grad (g<name>) is never assigned

<a id="a429"></a>**A429** · held · direct_e2e · target `nnscaler/codegen/schedule/schedule.py:_gen` (`_gen`)

> A hoisted adapter reads only outputs of the pending W node (the I input grads); recv-only adapters (empty inputs) also pass _depends_totally_on and are hoisted

Notes: Seen in the gencode of c1/c3/c4: recvs for the next I are emitted before backward_weight. Harmless because W does no communication

<a id="a430"></a>**A430** · held · code_reading · target `nnscaler/codegen/schedule/schedule.py:_gen` (`_gen`)

> Hoisting keeps the relative order of all adapters (it only moves a prefix of the adapters after W ahead of W), so p2p message matching between ranks is unchanged

Notes: The first adapter that is not hoisted flushes W, and the rest keep their order

<a id="a481"></a>**A481** · held · code_reading · target `nnscaler/codegen/schedule/schedule.py` (not placed in the code)

> Sender adapter order equals receiver adapter order for moves on the same pair.

Notes: checked in generated gencode0/1

## nnscaler/execplan/planpass/fusion.py

<a id="a76"></a>**A76** · held · code_reading · target `nnscaler/execplan/planpass/fusion.py:DiffFusion.apply` (`apply`)

> Each adapter is fused once even when it appears in several plans

Notes: shared visited set across plans; fusion is in place

<a id="a438"></a>**A438** · violated · disposable_script · target `nnscaler/execplan/planpass/fusion.py:DiffFusion.nnfuse` (`nnfuse`)

> For every fused fw/bw pair, the fused prim's backward collective uses the same rank group as the mirror adapter's prim.

Notes: allreduce/allreduce pair: fw ranks [1,3] vs bw ranks [0,1] (c1) or [0,1,2,3] (c2); only IdentityAllreduce takes bw kwargs.

<a id="a439"></a>**A439** · held · code_reading · target `nnscaler/execplan/planpass/fusion.py:DiffFusion.nnfuse` (`nnfuse`)

> Paired single prims (allgather/chunk, allgather/reduce_scatter, alltoall) act on the same dim in fw and bw.

Notes: bw layouts have the producer/consumer indmaps of the fw layouts, so the D dims coincide; only R/V grouping can differ.

## nnscaler/execplan/planpass/grouping.py

<a id="a105"></a>**A105** · violated · direct_e2e · target `nnscaler/execplan/planpass/grouping.py:Grouping.group` (`group`)

> A user recompute group is emitted as a single checkpoint per device

Notes: Non-differentiable adapters (cross-device move) cut forward segments with no regard for recompute ids (c2/c3 gencode).

## nnscaler/graph/function/dimops.py

<a id="a94"></a>**A94** · violated · direct_e2e · target `nnscaler/graph/function/dimops.py:IRDimops.align` (`align`)

> Identifiers generated by '*' expansion never coincide with kwarg names of the op

Notes: '* -> *' on a 2-D input expands to a,b; kwarg a=4 is then divided on a dim-0 split (c1)

<a id="a97"></a>**A97** · held · code_reading · target `nnscaler/graph/function/dimops.py:OpAnno._verify_and_fix_inner_dim_anno` (`_verify_and_fix_inner_dim_anno`)

> Non-leading identifiers inside a bracketed dim are never partitionable

Notes: forced to Freeze at parse; satisfy() returns False

## nnscaler/graph/function/function.py

<a id="a8"></a>**A8** · held · direct_e2e · target `nnscaler/graph/function/function.py:*` (not placed in the code)

> An annotation whose output shape differs from the traced output shape is rejected at parse time (verify_shape).

Notes: mean(dim=()) was rejected, so annotation bugs only stay silent when the shapes match.

<a id="a9"></a>**A9** · violated · direct_e2e · target `nnscaler/graph/function/function.py:ConvTranspose1D` (`ConvTranspose1D`)

> A '+' (value-partitioned) dim is used only when every other input is multiplied, not added (no bias term).

Notes: ConvTranspose1D/2D with bias use iC+ (convt_bias case).

<a id="a10"></a>**A10** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Softmax` (`Softmax`)

> The softmax / log_softmax dim is frozen in the annotation.

Notes: Not frozen when dim=None (implicit dim).

<a id="a13"></a>**A13** · held · code_reading · target `nnscaler/graph/function/function.py:_reduce_frozen/Norm/Max/Min/CumSum/Sort/Topk/LayerNorm/GroupNorm/_pool/Pad/Gather/Unfold` (`_reduce_frozen`, `Norm`, `Max`, `Min`, `CumSum`, `Sort`, `Topk`, `LayerNorm`, `GroupNorm`, `_pool`, `Pad`, `Gather`, `Unfold`)

> Non-additive reductions and normalized / spatial dims are frozen ('^') or constant.

Notes: No other wrong split found by reading the code.

<a id="a37"></a>**A37** · held · code_reading · target `nnscaler/graph/function/function.py:Item` (`Item`)

> .item() output is a non-constant IRObject that is never constant-folded

Notes: constant_foldable=False, is_constant=False

<a id="a40"></a>**A40** · held · direct_e2e · target `nnscaler/graph/function/function.py:Matmul` (`Matmul`)

> Broadcast batch dims of size 1 are annotated '1' and never share an identifier with a partitionable dim

Notes: c1 ok

<a id="a140"></a>**A140** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Full` (`Full`)

> The dtype that Full emits equals torch.full's inferred dtype when dtype is None

Notes: int fill gives float32 instead of int64, bool fill gives float32 instead of bool

<a id="a141"></a>**A141** · held · disposable_script · target `nnscaler/graph/function/function.py:NewFull/Zeros/Ones/Eye/CubeLinspace/CubeArange` (`NewFull`, `Zeros`, `Ones`, `Eye`, `CubeLinspace`, `CubeArange`)

> The default dtype of these creators matches PyTorch

Notes: new_full uses input.dtype; zeros/ones/eye/linspace use the default dtype; arange infers int64 or float

<a id="a143"></a>**A143** · violated · direct_e2e · target `nnscaler/graph/function/function.py:GetItem` (`GetItem`)

> A list index keeps advanced-indexing semantics

Notes: tuple(index) flattens it, but verify_shape always rejects it (ValueError), so it is never silent

<a id="a151"></a>**A151** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Fill` (`Fill`)

> Every IRTensor an op reads must be an op input, so codegen lifetime and adapters see it

Notes: Fill(value=IRTensor) stays a kwarg; known 11 fixed this for MaskedFill / Clamp / CrossEntropy only

<a id="a152"></a>**A152** · held · code_reading · target `nnscaler/graph/function/function.py:SetItem` (`SetItem`)

> setitem is never partitioned

Notes: all dims are '^'

<a id="a172"></a>**A172** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Mod` (`Mod`)

> The generated call for operator.mod on a tensor computes the same function as Tensor.__mod__ (torch.remainder)

Notes: signature forced to torch.fmod

<a id="a174"></a>**A174** · held · disposable_script · target `nnscaler/graph/function/function.py:FullLike/ZerosLike/NewTensor` (`FullLike`, `ZerosLike`, `NewTensor`)

> dtype=None is passed through so torch infers the dtype at runtime

Notes: int/bool inputs keep dtype

<a id="a181"></a>**A181** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Sub` (`Sub`)

> The IRPyFunc for a scalar op emits a function with the same Python result type as the traced operator (int/float, not a tensor)

Notes: torch.sub(size, 1) / torch.sub(item, 0.1) appear in gencode

<a id="a182"></a>**A182** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Add/Sub` (`Add`, `Sub`)

> Every kwarg of the traced call (alpha) is kept in the IR node in every branch

Notes: alpha is dropped in the IRPyFunc branch

<a id="a183"></a>**A183** · held · disposable_script · target `nnscaler/graph/function/function.py (tensor branches)` (not placed in the code)

> Tensor branches of the rewritten signatures (torch.add/sub/mul/div, F.* activations, torch.clamp, nonzero, transpose) compute the same values and dtypes as the traced op

Notes: 66 patterns on dp 1 rank, all equal (Mod/fmod excluded, already known)

<a id="a190"></a>**A190** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Ifexpr` (`Ifexpr`)

> An IRPyFunc with tensor inputs/outputs (ifexpr) passes gradients from its output to the selected input tensor.

Notes: Holds by accident under dp on fixall; under tp the forward-only adapters cut the gradient.

<a id="a191"></a>**A191** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Div` (`Div`)

> Scalar operands of Div only come from _operator.truediv (no rounding_mode).

Notes: torch.div accepts Python numbers with rounding_mode.

<a id="a192"></a>**A192** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Add/Sub/Mul/Div` (`Add`, `Sub`, `Mul`, `Div`)

> The folded value of a torch.* op on Python numbers has the same type and value as PyTorch's result.

Notes: PyTorch gives a float32 0-dim tensor; nnScaler folds a Python float.

<a id="a198"></a>**A198** · held · direct_e2e · target `nnscaler/graph/function/function.py:SetItem` (`SetItem`)

> setitem on a container obtained by getitem from a traced dict is visible to later getitems of the dict

Notes: runtime-emitted chain, c3

<a id="a218"></a>**A218** · held · code_reading · target `nnscaler/graph/function/function.py:SetItem` (`SetItem`)

> setitem is never partitioned.

Notes: All dims are '^'.

<a id="a226"></a>**A226** · violated · direct_e2e · target `nnscaler/graph/function/function.py:GetAttr` (`GetAttr`)

> Every field of a torch.return_types output that the user reads by name resolves to the matching IRTensor of the producing op

Notes: Only values/indices are mapped; logabsdet/eigenvalues/max/min become builtins.getattr on a plain tuple, which fails at runtime

<a id="a227"></a>**A227** · held · code_reading · target `nnscaler/graph/function/function.py:_RETURN_TYPE_FIELDS` (not placed in the code)

> In every torch.return_types type that has a values or indices field, that field is at position 0 or 1 respectively

Notes: max/min/sort/topk/kthvalue/median/mode/cummax/cummin/nanmedian all use (values, indices). Mapped Sort/Topk/CumMax/Max/Min IR outputs are in that order

<a id="a240"></a>**A240** · violated · direct_e2e · target `nnscaler/graph/function/function.py:CubeArange` (`CubeArange`)

> start/end/step are python numbers or non-tensor IRObjects whose .value is a number

Notes: A tensor end has .value of type TensorMetadata, which raises TypeError

<a id="a241"></a>**A241** · held · disposable_script · target `nnscaler/graph/function/function.py:Select` (`Select`)

> A 0-dim tensor index to select gives the same values as the reference

Notes: dp and data both OK

<a id="a307"></a>**A307** · violated · direct_e2e · target `nnscaler/graph/function/function.py (ops with an out parameter)` (not placed in the code)

> Every function.py handler that accepts out= either models the aliasing write or rejects out != None.

Notes: An AST scan shows that Topk, Nonzero, Where, TorchAny, Triu, Inverse, CompareGT/LT/GE/LE/EQ/NE, SVD, Diag, Gather and the creation ops never read 'out'. Triu (c3) and Where (c4) confirmed silent.

<a id="a374"></a>**A374** · held · code_reading · target `nnscaler/graph/function/function.py:SetItem` (`SetItem`)

> setitem on a tensor is never dim-partitioned by a policy (all identifiers '^').

Notes: IRDimops built with ShapeAnno '^' for obj/index/value.

<a id="a383"></a>**A383** · violated · direct_e2e · target `nnscaler/graph/function/function.py:CubeEinSum` (`CubeEinSum`)

> A dynamic dim traced as 1 never shares an identifier with a static-1 dim of another operand (otherwise it is unified with a provable constant)

Notes: held for the ellipsis branch (dyn_entries -> '1'), violated for explicit letters (ident_occurrences only handles differing lengths)

<a id="a385"></a>**A385** · violated · direct_e2e · target `nnscaler/graph/function/function.py:ScaledDotProductAttention` (`ScaledDotProductAttention`)

> The equal-prefix fast path must not share a label between a dynamic traced-1 dim and a static-1 dim

Notes: only _broadcast_prefix_dims checks dim tracks; the equal-shape shortcut (and the GQA equivalent query.shape[:-3]==...) skips it

<a id="a393"></a>**A393** · violated · direct_e2e · target `nnscaler/graph/function/function.py:L1Loss` (`L1Loss`)

> An op annotation must not give one identifier to two input dims that can broadcast against each other at runtime (here F.l1_loss input vs target)

Notes: L1Loss checks input.shape == target.shape only at trace time and shares all identifiers; pp move gets a static batch

<a id="a436"></a>**A436** · violated · disposable_script · target `nnscaler/graph/function/function.py:_reshape_anno` (`_reshape_anno`)

> An output dim given by a literal int size entry of view/reshape is constant

Notes: probe/probe_tracks.py C/D: view(2, n//2, -1) on a (2b,4) input gives dim0 const False, sym ('floordiv', ('mul', '#b', 2), 4)

<a id="a453"></a>**A453** · violated · direct_e2e · target `nnscaler/graph/function/function.py` (not placed in the code)

> Every mapped op that accepts out= either rejects a non-None out or honours it

Notes: Where and Triu silently drop out=; Add/Sub/Mul/Tril/etc. assert out is None

<a id="a478"></a>**A478** · held · disposable_script · target `nnscaler/graph/function/function.py:Item / builtins IRPyFunc` (`Item`)

> Scalar values taken from tensors (item/float/int) are recomputed at run time, not baked from the trace.

Notes: Gencode keeps builtins.float(...) and _operator.truediv at run time (BN momentum=None under 'cpu' matches eager).

<a id="a486"></a>**A486** · held · direct_e2e · target `nnscaler/graph/function/function.py:Size` (`Size`)

> torch.Tensor.size on a partitioned tensor reads the global length (an adapter materializes the full tensor first)

Notes: all_gather for a D split, all_reduce for a V split, in c1/c6 gencode

<a id="a529"></a>**A529** · violated · disposable_script · target `nnscaler/graph/function/function.py:BatchNorm (dp)` (`BatchNorm`)

> Replicas of a BatchNorm buffer across scale units stay identical after train_step

Notes: BatchNorm1d 0.29 / 0.46 divergence after 1-2 steps; BatchNorm2d (SyncBN) 0

<a id="a586"></a>**A586** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Topk` (`Topk`)

> A wrapper's default for a keyword it emits equals torch's default.

Notes: Topk dim=None vs torch dim=-1

<a id="a588"></a>**A588** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Softmax` (`Softmax`)

> The softmax dim is frozen even when PyTorch chooses it implicitly (dim=None).

Notes: no dim frozen when dim is None; LogSoftmax has the same code

<a id="a600"></a>**A600** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Mod` (`Mod`)

> The emitted function for _operator.mod on tensors has Python % (torch.remainder) semantics

Notes: emits torch.fmod

<a id="a608"></a>**A608** · violated · direct_e2e · target `nnscaler/graph/function/function.py (IRDimops kwargs)` (not placed in the code)

> Wrapper default values emitted as kwargs are accepted by the torch function and mean the same as torch's defaults

Notes: Topk dim=None (torch: int dim=-1)

<a id="a612"></a>**A612** · violated · direct_e2e · target `nnscaler/graph/function/function.py:Size/GetAttr` (`Size`, `GetAttr`)

> the runtime value passed to a consumer of x.size()/x.shape has the same type (torch.Size) as in PyTorch

Notes: re-emitted as plain tuple; torch.Size.numel fails

## nnscaler/graph/function/wrapnn.py

<a id="a137"></a>**A137** · violated · disposable_script · target `nnscaler/graph/function/wrapnn.py:emit_batchnorm2d` (`emit_batchnorm2d`)

> The process_group of a batch-partitioned wrapped BN equals exactly the ranks that execute this BN instance.

Notes: hybrid plan 4 / 2 stages: group (0,1,2,3), executing ranks {0,1}

<a id="a139"></a>**A139** · held · direct_e2e · target `nnscaler/graph/function/wrapnn.py:wrap_batchnorm2d_func` (`wrap_batchnorm2d_func`)

> SyncBN with batch split over the whole plan (plan == runtime == 2) equals full-batch BN, including momentum=None CMA and dummy microbatches.

Notes: GPU fixall 3/3 ok; scw ok

<a id="a468"></a>**A468** · violated · direct_e2e · target `nnscaler/graph/function/wrapnn.py:emit_batchnorm2d` (`emit_batchnorm2d`)

> A batch-partitioned wrapped BN has exactly one batch chunk per rank, so syncing over range(runtime_ngpus) covers each chunk exactly once.

Notes: Colocated chunks: nproc 1 gives no sync (per-chunk stats); nproc 2 with 2 chunks per rank pairs chunks across ranks.

<a id="a531"></a>**A531** · held · disposable_script · target `nnscaler/graph/function/wrapnn.py:emit_batchnorm2d` (`emit_batchnorm2d`)

> Wrapped BatchNorm2d under dp computes global-batch (SyncBN) statistics across scale units

Notes: loss / running stats equal single-device BN on the concatenated batch, difference 0

## nnscaler/graph/gener/concurrent.py

<a id="a16"></a>**A16** · violated · code_reading · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener._path` (`_path`)

> prim.is_valid() rejects primitives whose group size does not match the layout change.

Notes: Only AllToAllPrim has a non-trivial is_valid; 1-rank all_gather / all_to_all pass.

<a id="a70"></a>**A70** · violated · code_reading · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener._path` (`_path`)

> prim.is_valid() rejects the 1-rank prims produced by bogus edges

Notes: is_valid is only implemented for AllToAllPrim (continuity of idim); 1-rank all_gather/reduce_scatter/all_reduce pass

<a id="a134"></a>**A134** · violated · disposable_script · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen_general` (`gen_general`)

> gen_general can rebuild a full value from k value partials for any k

Notes: With 10 partials it merges pairs down to 5 (val k/5) and then raises 'Fail to build adapter'

<a id="a169"></a>**A169** · violated · direct_e2e · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen_subtensor` (`gen_subtensor`)

> The pairwise merge loop can reduce any complete set of value partials V(n) to the full value.

Notes: For n with an odd factor (3, 5, 6), accumable(pair) needs nchunks % 2 == 0, so the merge gets stuck and RuntimeError is raised (loud, not silent)

<a id="a170"></a>**A170** · held · code_reading · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen_subtensor` (`gen_subtensor`)

> When the merge loop stops with out == ctensor, every needed partial has been summed exactly once (no partial dropped or double-counted).

Notes: accum requires distinct, consecutive, aligned chunk ids under the nested valmap semantics. Duplicate replicas are never summed together. Extra unmerged remain_tensors are only redundant replicas.

<a id="a171"></a>**A171** · violated · code_reading · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen` (`gen`)

> The inshard condition makes sure each device holds exactly one producer tensor.

Notes: len(pdevs) == len(fptensors) is always true because pdevs is built from fptensors (it should be len(set(pdevs))). gen_intra_rvd's ctensor reorder assert then catches duplicate devices and falls back to gen_general, so I found no wrong values from it.

<a id="a215"></a>**A215** · violated · direct_e2e · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener._path` (`_path`)

> Generated prim chains are shape-consistent (the real tensor shape equals the labelled subtensor shape)

Notes: is_valid() checks only per-prim labels. The 1-rank all_gather passes and the consumer gets (4,4) for a (4,6) label

<a id="a440"></a>**A440** · held · disposable_script · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen_intra_rvd` (`gen_intra_rvd`)

> When fw and bw groups differ for gather/scatter pairs, RVD does not produce single paired prims.

Notes: 9 placements: groups differ -> AllReduce+Chunk 2-prim paths (not fused).

<a id="a575"></a>**A575** · violated · direct_e2e · target `nnscaler/graph/gener/concurrent.py:ConcurrentGener.gen` (`gen`)

> Tensors passed to the RVD path finders hold at most one producer and one consumer sub-tensor per device.

Notes: No-grad tensors skip local_producer_fusion. The inter-RVD branch has no duplicate-device guard and emits collectives over ranks [0,0,1,1]. The intra branch is protected only by the reorder assertion.

## nnscaler/graph/gener/gen.py

<a id="a1"></a>**A1** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:IRAdapterGener.local_producer_fusion` (`local_producer_fusion`)

> The split_dim branch can concatenate several dim-partitions of a tensor held by one device.

Notes: `set(len(dim_maps))` always raises TypeError; intended `len(set(dim_maps))`. Upstream test_producer_fusion covers only replicate + value split.

<a id="a2"></a>**A2** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:IRAdapterGener.local_consumer_multiref` (`local_consumer_multiref`)

> All consumers of a requires-grad tensor on one device consume the identical sub-tensor (otherwise assertion).

Notes: Enforced by assertion with a user-facing hint; blocks multiple different partitions of a grad-requiring input on one device (c8/c9/c13/c14).

<a id="a3"></a>**A3** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:IRAdapterGener._gen_activation` (`_gen_activation`)

> Value-partitioned producers with partial replication (2x2, interleaved device groups) and 3-way layouts get adapters delivering full values and summed gradients.

Notes: c1-c4, c6 OK on all bases.

<a id="a26"></a>**A26** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:local_consumer_multiref` (`local_consumer_multiref`)

> A local multiref inherits the recompute flag of its first consumer, and gradients still accumulate correctly when the other consumer is outside the region.

Notes: c1, c10

<a id="a28"></a>**A28** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:_get_gen_reducer_info` (`_get_gen_reducer_info`)

> A weight tied across PP stages without multiref gets a reducer that sums the per-stage contributions once, including DP replicas.

Notes: c4

<a id="a65"></a>**A65** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:_gen_activation` (`_gen_activation`)

> A non-tensor object produced in one stage and consumed two stages later reaches every consuming rank with its runtime value.

Notes: c5, dynamic batch

<a id="a86"></a>**A86** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Every rank that holds a trainable parameter either receives its gradient through a reducer or holds a copy that is identical to the trained one.

Notes: With pipeline_multiref_replicated_params=False and a gradient-free use in a later stage, there is no reducer and the copy goes stale.

<a id="a104"></a>**A104** · held · code_reading · target `nnscaler/graph/gener/gen.py:autoref / local_consumer_multiref / _gen_activation` (`autoref`, `local_consumer_multiref`, `_gen_activation`)

> In SPMD plans an inserted multiref or adapter always takes the recompute id of a neighbour it is adjacent to, so it never splits a contiguous user recompute group

Notes: Exceptions are a non-IRFwOperation neighbour (dataloader) and a global-order neighbour on another device in non-SPMD plans.

<a id="a106"></a>**A106** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> The split_dim fusion branch can run

Notes: set(len(...)) always raises TypeError.

<a id="a108"></a>**A108** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:_gen_activation / segment input dummies` (`_gen_activation`)

> The gradient of a pipeline segment input is complete (valmap (0,1)) on every device, so stage-boundary dX is never value-partitioned.

Notes: In the c1 gencode, an identity_allreduce reduces the V grad inside the segment, and create_dummy asserts valmap == (0,1).

<a id="a110"></a>**A110** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:_get_gen_reducer_info` (`_get_gen_reducer_info`)

> Whether a weight is classified as PP-shared depends only on that weight's consumers.

Notes: dev_groups are built from the output tids of all weight consumers on each device, so an unrelated op placed on one device turns the 2D weight from rejected (non-PP) into accepted (PP + all partitioned). c2 is OK, c3_2d_batch is rejected.

<a id="a112"></a>**A112** · held · code_reading · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Consumers of one sub-weight are either all replicas (same cid on every device) or all distinct partitions.

Notes: replicate() keeps the cid and partition() creates new cids, so a replicate-of-partition mix is rejected.

<a id="a119"></a>**A119** · held · disposable_script · target `nnscaler/graph/gener/gen.py:_gen_activation` (`_gen_activation`)

> A forward adapter inserted between two nodes of one recompute group inherits that group (recompute = previous node), so it never splits the region in SPMD plans

Notes: probe1: 1 checkpoint per rank in all 5 TP mixes

<a id="a131"></a>**A131** · inconclusive · code_reading · target `nnscaler/graph/gener/gen.py:_get_gen_reducer_info` (`_get_gen_reducer_info`)

> A nested partition whose first level is no-grad-reduce and second level grad-reduce on the same replicated weight yields duplicated valmaps (0,2),(1,2),(0,2),(1,2), which _is_grad_complete rejects with RuntimeError instead of reducing per sub-group

Notes: would be a clear compile-time rejection, not a silent error; the same structure was explored as a dead end in NH1_FU_gen_reducer_2d_weight_batch_partition

<a id="a159"></a>**A159** · held · code_reading · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Graph reducers are emitted in one global order, so two reducers on the same rank set appear in the same order on all their ranks (gather_params/all_gather order is consistent)

Notes: subweights_map insertion order is global; add_scale_reducers appends after

<a id="a162"></a>**A162** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_activation` (`gen_activation`)

> An adapter is generated for a kwarg consumer whose producer is value-partial.

Notes: c4 gencode: all_reduce output is passed as negative_slope.

<a id="a204"></a>**A204** · violated · disposable_script · target `nnscaler/graph/gener/gen.py adapter generation` (not placed in the code)

> Adapters that move tensors requiring grad are autograd-aware (adapter.nn.*).

Notes: around getattr/pos/tuple/abs pyfuncs: adapter.all_gather and adapter.chunk (forward-only)

<a id="a205"></a>**A205** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Every parameter that gets a gradient at runtime is registered in a reducer under dp.

Notes: collect_sub_weight skips ctensor.grad None; replicas diverge under dp (c_*_dp)

<a id="a243"></a>**A243** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py` (not placed in the code)

> An adapter is never inserted between a view op and an in-place op that writes through it

Notes: A forward-only all_gather (data/tp) or chunk (custom policy) sits between fullslice/view and mul_/add_/zero_/fill_.

<a id="a251"></a>**A251** · held · code_reading · target `nnscaler/graph/gener/gen.py:local_consumer_multiref` (`local_consumer_multiref`)

> Per device, the consumers that have a mirror read a single distinct sub-tensor of the full tensor (otherwise the assertion fires or a multiref is inserted)

Notes: This is why misbinding by order cannot happen.

<a id="a254"></a>**A254** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_consumer_multiref` (`local_consumer_multiref`)

> Every multiref output has a consumer that reads it through inputs(), so LifeCycle keeps it alive until use.

Notes: The kwarg consumer gets a multiref output that is deleted immediately (c3 gencode).

<a id="a260"></a>**A260** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> A colocated parameter used by two segments is registered with num_segments=2, so the reducer fires once after both segments' last backward

Notes: g_yaml4_tp2_none / h_yaml4_tp2_async OK

<a id="a309"></a>**A309** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> The split_dim branch can run for any device holding >1 dim-partitioned producer pieces

Notes: set(len(...)) TypeError: the branch is unreachable

<a id="a310"></a>**A310** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> Each quick-accum Accum node is inserted after the producers of both of its inputs

Notes: The reversed order in the mixed-nchunks branch puts it after the earlier producer only

<a id="a311"></a>**A311** · held · code_reading · target `nnscaler/graph/gener/gen.py:local_consumer_multiref` (`local_consumer_multiref`)

> Requires-grad tensors consumed with different slices by pieces on one device are rejected

Notes: An assert asks the user to call graph.multiref; blocks the weight/activation k-split variants

<a id="a318"></a>**A318** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> After fusion, every reader of the original ftensor (including segment / graph outputs) reads the fused tensor

Notes: segment outputs are not rewired (c1, c5)

<a id="a319"></a>**A319** · held · code_reading · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> ptensors of a device are in graph order when the quick-accum chain is built (same-nchunks branch)

Notes: gen() calls _reorder_producer_consumer; updates during _local_optimize preserve per-device order

<a id="a326"></a>**A326** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> After fusion, graph outputs refer to the fused ftensor (as consumers do)

Notes: graph output loss keeps the old ftensor; an extra adapter is created from the raw pieces

<a id="a328"></a>**A328** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> split_dim catdim search is executable

Notes: set(len(dim_maps)) TypeError

<a id="a337"></a>**A337** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> After fusion every consumer of the value-split tensor, including graph outputs, reads the fused tensor

Notes: The loss graph output stays on the old ftensor; the Accum output is dead

<a id="a346"></a>**A346** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> Every consumer of a requires-grad, locally fused tensor has a non-None input grad (ctensor.grad)

Notes: A .detach() consumer has ctensor.grad None, giving AttributeError at gen.py:1120 (c8 vs control c9)

<a id="a354"></a>**A354** · violated · disposable_script · target `nnscaler/graph/gener/gen.py:local_consumer_multiref` (`local_consumer_multiref`)

> A param read by two forward ops on one device is fed through a clone_level=1 multiref.

Notes: In probe s3 under a graph.assign policy, w1 and w2 are each read directly by two ops (no multiref). Values were still correct, because each op re-gathers.

<a id="a372"></a>**A372** · held · disposable_script · target `nnscaler/graph/gener/gen.py:_gen_activation` (`_gen_activation`)

> When a tensor is both a graph output and consumed, the producer's gradient is exactly the sum of the consumer gradient and the output gradient

Notes: Non-end2end with backward of loss + <h,c>: exact under tp/data/fn/dp

<a id="a412"></a>**A412** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Each device holds at most one sub-tensor of each attribute (otherwise the copies are separate storage)

Notes: checked only for attributes with a gradient; buffers and frozen params pass through

<a id="a455"></a>**A455** · held · direct_e2e · target `nnscaler/graph/gener/gen.py + runtime/module.py merge` (not placed in the code)

> An integer buffer updated in place (add_) in forward survives tp, merge_state_dicts and reload under another plan

Notes: c8 OK on all bases with one scale unit

<a id="a465"></a>**A465** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:gen_activation` (`gen_activation`)

> A non-constant IRObject produced in one pipeline stage and consumed in another is moved per microbatch

Notes: move_object adapters in gencode0/1, losses match

<a id="a470"></a>**A470** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:_local_optimize` (`_local_optimize`)

> Colocated dim-split producers of a no-grad tensor are merged correctly by local split/smerge adapters.

Notes: The ctl_tanh_coloc control is OK on all bases.

<a id="a511"></a>**A511** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py + codegen` (not placed in the code)

> Every device that reads a buffer also runs every in-place update of that buffer (or nnScaler rejects the plan)

Notes: c5: update assigned to dev 0, reader on [0,1]; accepted, and rank 1 reads stale values

<a id="a515"></a>**A515** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> Every inserted Accum node is placed after the producers of both of its inputs

Notes: Violated when nchunks differ (reversed ptensors): Accum(3/4, 2/4) placed before the 3/4 producer

<a id="a516"></a>**A516** · violated · direct_e2e · target `nnscaler/graph/gener/gen.py:local_producer_fusion` (`local_producer_fusion`)

> All readers of the fused full tensor (consumers and segment outputs) are redirected to the fused tensor

Notes: Segment outputs keep the old tensor; the fused Accum is dead code and an adapter re-merges the partial values

<a id="a523"></a>**A523** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:IRAdapterGener.local_consumer_multiref` (`local_consumer_multiref`)

> Before build_expander, each device has at most one grad-carrying consumer per stage-input partition

Notes: h1: two grad consumers of the same partition were merged by a per-device multiref

<a id="a551"></a>**A551** · held · direct_e2e · target `nnscaler/graph/gener/gen.py:_gen_activation (non-tensor objects)` (`_gen_activation`)

> A dynamic IRObject that a kwarg of a later stage's op consumes gets an ObjectMovePrim and is not replaced by its traced value

Notes: c1/c3: generated stage code uses the received identity output

<a id="a591"></a>**A591** · held · code_reading · target `nnscaler/graph/gener/gen.py:gen_weight` (`gen_weight`)

> Graph-level reducers are inserted in one global order and every device appends the reducers containing it in that order, so ranks sharing a reducer may see a different number of earlier reducers.

Notes: This is the cause of the per-rank opt_idx mismatch

## nnscaler/graph/gener/rvd/inter.py

<a id="a18"></a>**A18** · held · code_reading · target `nnscaler/graph/gener/rvd/inter.py:InterTransition.transitionable` (`transitionable`)

> Inter edges require exact multiples/divisors for every changed factor.

Notes: Explicit max%min guard present; the intra counterpart lacks it.

<a id="a64"></a>**A64** · held · direct_e2e · target `nnscaler/graph/gener/rvd/inter.py:InterTransition.transitionable` (`transitionable`)

> When the producer and consumer group sizes do not divide (2 vs 3), there is no inter-RVD edge and gen_general builds a correct point-to-point adapter.

Notes: c2/c3 OK

<a id="a109"></a>**A109** · held · disposable_script · target `nnscaler/graph/gener/rvd/inter.py:InterPathFinder.estimate_cost` (`estimate_cost`)

> RVGatherPrim/RVScatterPrim are only selected when async_comm disables the 24x inter-hop factor.

Notes: Checked V(2)->R(1) and V(4)->R(1) on 9 shapes, with and without async_comm.

<a id="a213"></a>**A213** · violated · disposable_script · target `nnscaler/graph/gener/rvd/inter.py:InterPathFinder.init_graph` (`init_graph`)

> Every intra hop on either side of an inter path changes R/V/D factors by the same integer ratio

Notes: 742 of the enumerated pairs use 3/2-ratio intra edges copied from IntraPathFinder.init_graph

<a id="a214"></a>**A214** · held · code_reading · target `nnscaler/graph/gener/rvd/inter.py:InterTransition.transitionable` (`transitionable`)

> The inter hop itself only accepts exact multiples or divisors

Notes: max%min check present on main

## nnscaler/graph/gener/rvd/intra.py

<a id="a14"></a>**A14** · violated · direct_e2e · target `nnscaler/graph/gener/rvd/intra.py:IntraTransition.transitionable` (`transitionable`)

> Every edge in the intra RVD graph changes exactly one factor by an integer multiple k and the paired factor by the same k (src[decd] == dst[decd]*k and dst[incd] == src[incd]*k).

Notes: Edges (1,1,2,3)->(1,1,3,2) and (2,1,1,3)->(3,1,1,2) exist on 6 devices; chunks=1 primitives emitted.

<a id="a15"></a>**A15** · violated · direct_e2e · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.device_align` (`device_align`)

> A successful align of the final layout (labels + devices) implies the primitive chain realises the labelled slices.

Notes: align only compares subtensor ids and devices of the grid labels, never the shapes the primitives produce.

<a id="a67"></a>**A67** · violated · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.init_graph` (`init_graph`)

> No chosen optimal path contains an edge whose decreased and increased factors differ by a non-integer ratio

Notes: probes/enum6c.py: 10 bogus edges among 16 nodes for (12,12) on 6 devices; 179/240 pairs use bogus hops or 1-rank collectives; 12 devices: 1414/1560

<a id="a68"></a>**A68** · violated · code_reading · target `nnscaler/graph/gener/rvd/intra.py:IntraAutoPlacer` (`IntraAutoPlacer`)

> IntraAutoPlacer.auto_place/advice is reachable from parallelize

Notes: grep: no caller of IntraAutoPlacer/auto_place/advice outside intra.py, so bogus-path placements cannot be chosen through it

<a id="a69"></a>**A69** · violated · direct_e2e · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.device_align` (`device_align`)

> A path accepted by device_align realises the labelled output slices (correct shape and values) at runtime

Notes: c1/c5: right shapes, wrong values (partials not fully summed); c3: wrong shape (6,8) vs (6,12)

<a id="a132"></a>**A132** · violated · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraTransition.transition` (`transition`)

> Every collective emitted by an intra-RVD adapter spans at least 2 ranks (chunks >= 2)

Notes: ranks=[0] reduce_scatter / all_gather in gencode for the yaml Megatron spec and for most tp seeds at plan_ngpus=6

<a id="a133"></a>**A133** · violated · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.init_graph` (`init_graph`)

> Building the RVD graph for ndevs devices never raises for any ndevs

Notes: ndevs=10: estimate_cost of (2,5)->(5,2) asserts 'not dividable value chunks: 5 // 2'; the exception is caught per adapter, so every 10-device intra-RVD falls back to gen_general

<a id="a518"></a>**A518** · violated · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraTransition.transitionable` (`transitionable`)

> Every accepted intra hop has src[decd] % dst[decd] == 0 and dst[incd] % src[incd] == 0 (whole-number factor), so chunks = src[decd]//dst[decd] reproduces dst

Notes: Fails for every 2<->3 hop on 6 devices (and 12); 600+ such hops show up in optimal paths with dst V==1

<a id="a519"></a>**A519** · held · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.get_optimal_path` (`get_optimal_path`)

> For a consumer layout with V==1, no optimal path contains an R->V (VChunkPrim) hop

Notes: Holds for integer-factor hops under default flags; violated only by bogus 3/2 hops with disable_reduce_scatter_adapter

<a id="a521"></a>**A521** · violated · disposable_script · target `nnscaler/graph/gener/rvd/intra.py:IntraPathFinder.get_backup_path` (`get_backup_path`)

> get_backup_path concatenates two path sequences of the same type

Notes: get_optimal_path returns a list when src == dst and a tuple otherwise, so tuple + list raises TypeError. Only reachable from IntraAutoPlacer.advice, which nothing in nnscaler calls (dead code); not reported.

## nnscaler/graph/graph.py

<a id="a27"></a>**A27** · held · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.group` (`group`)

> When a stage-0 tensor is both consumed in the stage and a stage output, its gradient sums the in-stage consumer grad and the incoming segment-output grad exactly once.

Notes: c6, c7 (legacy staging without multiref)

<a id="a55"></a>**A55** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> Nodes trimmed from the head of a recompute region produce tensors that the region never writes in place

Notes: A no-grad abs() output trimmed out, then mul_/add_ inside the region; checkpoint backward version error on all bases

<a id="a85"></a>**A85** · held · disposable_script · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> A detach inserted after a recomputed stage-end op never runs inside the checkpoint, because the group tail is trimmed when its inputs have no grad.

Notes: In the gencode the detach comes after the nnscaler.runtime.function.checkpoint call.

<a id="a101"></a>**A101** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.partition` (`partition`)

> A partition algorithm only value-splits outputs when backward is needed (from the docstring); a value-split input that requires grad is never produced.

Notes: A register_op TransformRule with DimopSplit.V() on an input is accepted. Each chunk gets grad valmap (0,1).

<a id="a115"></a>**A115** · held · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> Group trimming removes no-grad ops only at the head/tail; an in-place buffer update in the middle stays in the group.

Notes: main trims an EMA update that directly follows the (trimmed) first Linear; fixall keeps it (finding 23 fix).

<a id="a118"></a>**A118** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> IRGraph.recompute rejects groups whose per-device contents differ around a collective adapter.

Notes: It only checks node types, offload and the same segment. The asymmetric group is accepted and then hangs at runtime.

<a id="a121"></a>**A121** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> A node that head trimming leaves out of a user region is never written in place by a node inside the region

Notes: c1: a trimmed s = x*0.5 is written by s.add_ inside the region; checkpoint input version check fails in backward

<a id="a129"></a>**A129** · held · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.partition` (`partition`)

> A nested partition of a sub-node whose input grad valmap is (0,1) because of no-grad-reduce keeps (0,1) when the second split is also marked no-reduce for that input

Notes: n1/n2

<a id="a262"></a>**A262** · held · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> Trimming leading or trailing no-grad nodes never reorders them relative to the rest of the segment

Notes: fixall trims fullslice+mul_ (grad None after its infer_grad change) from the tail; they are emitted after the checkpoint and before the reader

<a id="a364"></a>**A364** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> Ops with side effects (in-place param writes) run once per forward even inside a recompute group

Notes: Holds at the group boundary (leading no-grad ops are stripped: rc_dbl_z0 OK); violated in the middle (rc_mid_z0)

<a id="a448"></a>**A448** · held · disposable_script · target `nnscaler/graph/graph.py:IRGraph.load` (`load`)

> IDGenerator state restored from graph.ckp equals the state of a fresh trace of the same module/input

Notes: (83,29,684) for both

<a id="a512"></a>**A512** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.recompute` (`recompute`)

> A head/tail node left out of the region (no gradient) has no effect that the region's replay depends on.

Notes: In-place buffer updates (attr-only inputs, all([]) True) are trimmed; the region reads the buffer live in replay.

<a id="a514"></a>**A514** · held · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.offload` (`offload`)

> Offload groups preserve eager semantics for in-place buffer updates around the group.

Notes: c_restore_offload OK.

<a id="a520"></a>**A520** · held · code_reading · target `nnscaler/graph/graph.py:IRGraph.partition + segment.py:infer_grad` (`partition`)

> The consumer side of every built-in adapter has V==1 (forward inputs never V-split by built-in rules; producer output grads always valmap (0,1))

Notes: V on an input needs a user TransformRule (register_op)

<a id="a547"></a>**A547** · violated · direct_e2e · target `nnscaler/graph/graph.py:IRGraph.staging.insert_identity` (`insert_identity`)

> A staging identity gets a gradient only if some consumer in its stage produces one

Notes: igrad/ograd set whenever tensor.requires_grad (c9/c9b/c9c)

<a id="a550"></a>**A550** · held · code_reading · target `nnscaler/graph/graph.py:IRGraph.staging` (`staging`)

> consumer.inputs().index(pobj) is reached only for IRTensors; non-tensor IRObjects (also those in kwargs) go through replace_input

Notes: Tensor kwargs (known issue 11; Fill value= still a kwarg in fixall) would raise ValueError here

## nnscaler/graph/parser/converter.py

<a id="a35"></a>**A35** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After an in-place op, every later reader of any tensor that aliases the written storage reads the in-place op's output

Notes: Only users of args[0] are redirected; the base of a view keeps pointing to the pre-write value (c1)

<a id="a80"></a>**A80** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> Every later reader of the written storage is rewired to the in-place op's output

Notes: Only readers of the same fx node are rewired; a view, another get_attr of the same buffer, or the base of a view are not

<a id="a90"></a>**A90** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> A later read of a buffer after an in-place update of that buffer depends (in the IR) on the update's output

Notes: gencode reads self.ema_51 directly after mul__52 = mul_(self.ema_51); no edge, so staging/scheduling ignores the write

<a id="a194"></a>**A194** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> Redirecting later uses of an operator.i* operand to the op output is only valid when the operand is mutable (tensor/list); for int/float/tuple the alias keeps the old value

Notes: c1, c5

<a id="a196"></a>**A196** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After an in-place write through a view, later readers of the base tensor see the write

Notes: holds in dp with add_ (shared storage, c4c) but not under tp (c4d) nor with += (c4b)

<a id="a211"></a>**A211** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> Views created before an in-place write on their base observe the write

Notes: Holds in dp (true views) but not under tp (inv_view_tp)

<a id="a217"></a>**A217** · violated · code_reading · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> The rewrite runs for every in-place method whose first argument is a tensor.

Notes: The check is meta['type'] == torch.Tensor, so in-place ops on a Parameter get_attr are skipped. No wrong values seen without ZeRO-3.

<a id="a224"></a>**A224** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After the rewrite, every later read of the written storage uses the in-place op's output.

Notes: Only later uses of the same fx node are redirected. The view base h and the persistent buffer (read again at the next step) are not.

<a id="a242"></a>**A242** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After x = base[...]; x.op_(), every later reader of base depends on the in-place node in the IR

Notes: Only uses of the view node are redirected. head(h) has no dependency on mul_, whose output is dead.

<a id="a296"></a>**A296** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_customized_leaf_functions` (`_customized_leaf_functions`)

> A registered op that passes the 'resolves to its registered runtime function' check is traced as a call_function of that runtime function

Notes: When __qualname__ != __name__, get_wrapped_leaves turns it into call_method '<name>'

<a id="a365"></a>**A365** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> Every later reader of a tensor written in place depends on the in-place op's output

Notes: Holds for local values, but not for parameters: linear reads self.up_weight via the multiref alias, not the masked_fill_/clamp_ output

<a id="a476"></a>**A476** · held · disposable_script · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After an in-place op on a lookup result, later uses of the same Python variable read the in-place op's output, not the lookup

Notes: The gencode shows mul_ output feeding later ops. Only a fresh data['x'] re-lookup is affected

<a id="a491"></a>**A491** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> After an in-place write, every later reader of any alias of the written storage reads the written value

Notes: Only later users of the same fx node (args[0]) are redirected. Repeated dict lookups, identity casts and views of the same storage are independent IR values, and a pipeline move gives them separate storage (c1-c4)

<a id="a503"></a>**A503** · violated · direct_e2e · target `nnscaler/graph/parser/converter.py:_rewrite_inplace_ops` (`_rewrite_inplace_ops`)

> Every read of a buffer after an in-place Tensor-method update of that buffer depends, in the IR, on the update's SSA output

Notes: The later self.ema read is emitted as an attribute read (self.ema_56) with no producer edge, so pipeline stages read stale or future state

## nnscaler/graph/parser/frame.py

<a id="a255"></a>**A255** · violated · direct_e2e · target `nnscaler/graph/parser/frame.py:save_np_buffer_content` (`save_np_buffer_content`)

> npbuffer.pt holds the non-persistent buffer values of the module as given to parallelize (before any forward).

Notes: it is written after concrete_trace ran forward on the real module (cpu/reuse_cache), c1

<a id="a338"></a>**A338** · violated · direct_e2e · target `nnscaler/graph/parser/frame.py:save_np_buffer_content` (`save_np_buffer_content`)

> npbuffer.pt holds the non-persistent buffer values of the module as constructed (before any forward)

Notes: holds the post-trace value both for reassign and for in-place updates

<a id="a423"></a>**A423** · violated · direct_e2e · target `nnscaler/graph/parser/frame.py:Frame.save_attr_map` (`save_attr_map`)

> name.replace('.', '_') is injective over the module's attribute names

Notes: lin.weight and lin_weight both map to lin_weight; load fails

## nnscaler/graph/parser/mapping.py

<a id="a79"></a>**A79** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> An augmented assignment on a tensor (x += y, x *= y) is lowered to an op that mutates x in place, so aliases of x observe it

Notes: Emitted as torch.add / torch.mul out of place; fails at nproc=1

<a id="a193"></a>**A193** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> Every mapped Python function accepts the full Python signature (e.g. math.log base).

Notes: math.log -> Log(input) only.

<a id="a195"></a>**A195** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> A tensor '+=' / '*=' keeps PyTorch's in-place semantics (writes through views)

Notes: lowered to torch.add/torch.mul out-of-place; c4b

<a id="a206"></a>**A206** · violated · code_reading · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> Every operator.i* in-place op that torch_fx_patcher.side_effectful_inplace_ops lists has a SignFx2Op mapping.

Notes: only _operator.iadd and _operator.imul are mapped; isub/itruediv/ifloordiv/imod/ipow/iand/ior/ixor/ilshift/irshift fall to generic IRPyFunc

<a id="a210"></a>**A210** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> Every operator.i* that the tracer marks side-effectful has a differentiable lowering

Notes: isub/itruediv/... have no mapping, so they fall back to IRPyFunc without backward; the gradient is cut under tp (isub_tp)

<a id="a223"></a>**A223** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py:SignFx2Op.kOpMap` (not placed in the code)

> A Python augmented assignment on a tensor (x += y, x *= y) must keep its in-place side effect on the storage of x (buffers, views' bases).

Notes: iadd/imul are emitted as torch.add/torch.mul, out of place. The in-graph SSA reads are redirected, but the write to the buffer or the view base is lost.

<a id="a238"></a>**A238** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py` (not placed in the code)

> iadd/imul mapping preserves the dtype of the left operand

Notes: torch.add promotes

<a id="a585"></a>**A585** · violated · disposable_script · target `nnscaler/graph/parser/mapping.py:SignFx2Op.kOpMap` (not placed in the code)

> Every keyword of the torch / F target is a parameter of the mapped wrapper.

Notes: missing: cumsum dtype, l1_loss weight, mm/bmm/baddbmm/addmm out_dtype (probes/sig_main.txt)

<a id="a597"></a>**A597** · violated · disposable_script · target `nnscaler/graph/parser/mapping.py:SignFx2Op.kOpMap` (not placed in the code)

> Every wrapper keyword default that is forwarded to IRDimops kwargs equals torch's default

Notes: probes/sig_sweep.py: only Topk dim=None (known) differs and is forwarded; others dropped or torch-compatible

<a id="a598"></a>**A598** · violated · disposable_script · target `nnscaler/graph/parser/mapping.py:SignFx2Op.kOpMap` (not placed in the code)

> Each wrapper's positional parameter order matches the positional order of every torch function mapped onto it

Notes: probes/order_sweep.py: torch.softmax (dtype is 3rd) vs Softmax(_stacklevel 3rd); confirmed e2e

<a id="a609"></a>**A609** · violated · direct_e2e · target `nnscaler/graph/parser/mapping.py:_operator.iadd/imul` (not placed in the code)

> Mapping an augmented assignment to an out-of-place op preserves semantics

Notes: Only when no alias (view) of the target is read afterwards; views taken earlier keep the stale value

## nnscaler/graph/parser/parser.py

<a id="a126"></a>**A126** · held · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_get_attr_node` (`_parse_prim_get_attr_node`)

> A frozen nn.Parameter is traced as a persistent buffer (not a param), so it is never in the Reducer and never ZeRO-3 sharded

Notes: generated code uses register_buffer('tw_..', persistent=True)

<a id="a173"></a>**A173** · held · code_reading · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> IR output tensor dtype is taken from the traced value (frame), so IR dtype == PyTorch dtype; only emitted kwargs can make runtime dtype differ

Notes: set_output(i, vals[i]) replaces the function.py placeholder

<a id="a185"></a>**A185** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> The value the frame holds for a container after an IRPyFunc call equals the traced (concrete) value

Notes: list in-place methods; the parser has a TODO saying it does not check frame vs. op values

<a id="a186"></a>**A186** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_get_qualified_name_of_call_method` (`_get_qualified_name_of_call_method`)

> The receiver type in a call_method signature matches the runtime type of the emitted receiver

Notes: torch.Size receiver is emitted as a tuple

<a id="a222"></a>**A222** · violated · disposable_script · target `nnscaler/graph/parser/parser.py:_get_qualified_name_of_call_method` (`_get_qualified_name_of_call_method`)

> For every Tensor method X with callable torch.X, torch.X(self, *args, **kw) == self.X(*args, **kw)

Notes: docstring signature scan: where, polygamma swap argument roles; tile(*dims) is variadic only as a method

<a id="a228"></a>**A228** · held · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method (case1)` (`_parse_prim_function_method`)

> An unmapped torch op with a tuple output (single IRFwOperation output holding a tuple of IRFullTensors) gets correct gradients for the tensors inside the tuple

Notes: kthvalue().values OK under dp and tp; slogdet()[1] OK on fixall

<a id="a299"></a>**A299** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_get_attr_node` (`_parse_prim_get_attr_node`)

> Every get_attr tensor that requires grad is a leaf parameter of the original module.

Notes: A non-leaf view (enc.weight.t(), w[0]) stored in m.__dict__ is promoted with as_param() into a new independent parameter.

<a id="a308"></a>**A308** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> IRTensors in the kwargs of an unknown op are op inputs, so codegen can reference them.

Notes: The out=<buffer> kwarg is emitted as a bare local name (c2, c6). This is the same symptom class as known #11, but at a different site: fixall only fixed CrossEntropy, Clamp and MaskedFill in function.py.

<a id="a315"></a>**A315** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> An IRPyFunc output is constant only if no input, positional or keyword, is a non-constant IRObject

Notes: only input_vals are checked, so dict(bsz=dynamic) is constant and folded

<a id="a417"></a>**A417** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_get_attr_node` (`_parse_prim_get_attr_node`)

> An IR buffer is persistent iff the original module saves the tensor in its state_dict

Notes: persistence is taken from the first alias name in named_buffers()

<a id="a485"></a>**A485** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> Every tensor an op reads or writes, kwargs included, is an input of its IR node, so it is registered and named correctly in codegen.

Notes: The unknown-op fallback keeps out= tensors in kwargs, which gives a NameError.

<a id="a571"></a>**A571** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_parse_prim_function_method` (`_parse_prim_function_method`)

> A case-3 IRPyFunc output is non-constant whenever any input, positional or keyword, is non-constant

Notes: only input_vals are checked (FIXME); max((), default=dyn) is constant

<a id="a599"></a>**A599** · violated · direct_e2e · target `nnscaler/graph/parser/parser.py:_get_qualified_name_of_call_method` (`_get_qualified_name_of_call_method`)

> Forwarding torch.Tensor.X to torch.X preserves argument meaning (self is torch.X's first argument)

Notes: Tensor.where(cond, other) -> torch.where(self, cond, other)

<a id="a607"></a>**A607** · violated · disposable_script · target `nnscaler/graph/parser/parser.py:_get_qualified_name_of_call_method` (`_get_qualified_name_of_call_method`)

> For every forwarded Tensor.X, x.X(*a, **k) == torch.X(x, *a, **k)

Notes: Violated for where, polygamma, norm (positional dtype), varargs IntArrayRef methods, split(split_size=)

<a id="a613"></a>**A613** · held · code_reading · target `nnscaler/graph/parser/parser.py:_parse_prim_get_attr_node` (`_parse_prim_get_attr_node`)

> self.training-derived values are never folded under constant_folding=True

Notes: get_attr 'training' gets is_constant=False IRPyFunc; _derived_object propagates non-constant

## nnscaler/graph/parser/register.py

<a id="a96"></a>**A96** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> Any user kwarg name of a registered op is stored as an op kwarg

Notes: kwarg `name` collides with IRDimops.__init__(name=...) -> TypeError (c3)

<a id="a230"></a>**A230** · held · direct_e2e · target `nnscaler/graph/parser/register.py:udfop` (`udfop`)

> An annotated tensor passed by keyword ends up in IRDimops.inputs, not in kwargs

Notes: dp and tp OK; the gencode shows it as a positional argument

<a id="a252"></a>**A252** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> Every tensor argument of a registered op call ends up in node.inputs() (never in node.kwargs).

Notes: Tensors passed by keyword (or positionally beyond the annotation's inputs) are kept in kwargs; codegen/multiref/attribute registration then break (c1, c2, c3).

<a id="a253"></a>**A253** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> An input filled from kwargs can be passed positionally to the runtime function.

Notes: Keyword-only parameters cannot; generated code raises TypeError (c4).

<a id="a267"></a>**A267** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> Every positional arg beyond the annotated inputs is re-emitted with the same value and the same binding (keyword emission equals positional binding).

Notes: Fails for *args (truncated + keyword), positional-only (TypeError), autograd apply (no kwargs), new-style autograd (name list shifted by one).

<a id="a268"></a>**A268** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> arg_names for an autograd.Function.apply equals forward's parameters without ctx.

Notes: For setup_context-style forward (no ctx) list(params)[1:] drops the first real input.

<a id="a270"></a>**A270** · held · direct_e2e · target `nnscaler/graph/parser/register.py:register_op.udfop` (`udfop`)

> Annotating every non-tensor positional with '?' avoids the kwarg conversion and computes correctly.

Notes: c1c_control_anno_q OK on all bases.

<a id="a298"></a>**A298** · violated · direct_e2e · target `nnscaler/graph/parser/register.py:register_op` (`register_op`)

> register_op rejects functions not defined at module level, as the docs require

Notes: staticmethod aliases, bound methods, factory closures and __name__-only decorators are all accepted at registration

<a id="a435"></a>**A435** · held · direct_e2e · target `nnscaler/graph/parser/register.py:apply_shape_fn` (`apply_shape_fn`)

> A SymDim derived from a mark_dynamic batch keeps the output dim dynamic so later x.size() reads are emitted at runtime

Notes: a_dp gencode uses torch.Tensor.size at runtime

## nnscaler/graph/parser/value_tracker.py

<a id="a167"></a>**A167** · held · direct_e2e · target `nnscaler/graph/parser/value_tracker.py` (not placed in the code)

> Shape-derived values of mark_dynamic dims are emitted as runtime torch.Tensor.size calls, not as traced literals

Notes: Checked in the c1 fixall gencode and by OK verdicts across c1, c2, c4, c5, c7b

<a id="a443"></a>**A443** · held · disposable_script · target `nnscaler/graph/parser/value_tracker.py:_track_node` (`_track_node`)

> No batch-derived output dim of the common shape ops is marked constant

Notes: probe_tracks.py over about 40 ops

<a id="a552"></a>**A552** · held · code_reading · target `nnscaler/graph/parser/value_tracker.py:_collect_input_tracks` (`_collect_input_tracks`)

> Output dim tracks of unregistered ops depend on kwargs too (iobjs)

Notes: Unlike parser case 3 is_constant, which checks only input_vals

<a id="a579"></a>**A579** · held · disposable_script · target `nnscaler/graph/parser/value_tracker.py:ValueTracker._track_node` (`_track_node`)

> Every output dim whose runtime length follows a mark_dynamic dim is tracked non-constant (except case-3 IRPyFunc kwargs, already reported)

Notes: 94 patterns probed on fixall; only max((), default=b), dict(n=b)['n'] (kwargs, known) and unbind count (documented warning) were C

## nnscaler/graph/schedule/interleaved_1f1b.py

<a id="a34"></a>**A34** · held · direct_e2e · target `nnscaler/graph/schedule/interleaved_1f1b.py:_calculate_single_rank_operations` (`_calculate_single_rank_operations`)

> With microbatches_per_round > pp_group_size (nmicros=3, 2 groups) each local stage still gets every microbatch's F/I/W exactly once, in order.

Notes: zb_n3_s4 / zb_n3_s2 OK.

<a id="a421"></a>**A421** · held · disposable_script · target `nnscaler/graph/schedule/interleaved_1f1b.py:_add_bubbles_to_actions` (`_add_bubbles_to_actions`)

> For every accepted zero_bubble (n, k, p), each stage gets exactly one F, I and W per microbatch, in dependency and FIFO order

Notes: simzb.py with n<=4, k<=3, p<=9

## nnscaler/graph/schedule/predefined.py

<a id="a66"></a>**A66** · violated · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_1f1b_interleaved` (`sched_1f1b_interleaved`)

> A schedule that the policy accepts runs every backward adapter that a backward segment's inputs depend on.

Notes: c6: with 3 stages on 2 groups the gradient-receive adapters are missing

<a id="a272"></a>**A272** · violated · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_1f1b` (`sched_1f1b`)

> Forward-time state mutations of a microbatch are not visible to an earlier microbatch's backward (the schedule must not reorder F(k+1) before B(k) with respect to module state).

Notes: c3 (crash) / c4 (silent): 1f1b stage 0 runs F0 F1 B0, and nothing snapshots or rejects stateful buffers.

<a id="a279"></a>**A279** · violated · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_zero_bubble` (`sched_zero_bubble`)

> On every stage, the backward weight W(m) runs before the forward F(m+1).

Notes: The last stage runs F1 before W0, so module state mutated in forward is shared across the microbatch boundary (lm_* cases).

<a id="a280"></a>**A280** · held · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_1f1b` (`sched_1f1b`)

> The last stage runs F(m) B(m) F(m+1).

Notes: lm_ng_1f1b and lm_data_1f1b are OK.

<a id="a305"></a>**A305** · held · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_zero_bubble` (`sched_zero_bubble`)

> For each segment, I order equals F order and W order equals I order, for nmicros 2/3/4/6 and 2-3 local stages per group

Notes: No FIFO mismatch warnings or wrong values

<a id="a420"></a>**A420** · held · disposable_script · target `nnscaler/graph/schedule/predefined.py:sched_1f1b_interleaved` (`sched_1f1b_interleaved`)

> A plan accepted with m = n*k always follows the i mod n placement

Notes: sim2.py: every non-mod complete map with <= 6 stages and <= 3 groups makes add_block raise a conflict

<a id="a422"></a>**A422** · held · code_reading · target `nnscaler/graph/schedule/predefined.py:sched_zero_bubble` (`sched_zero_bubble`)

> zero_bubble rejects m % n != 0 and placements that are not round-robin

Notes: Explicit ValueErrors. 1f1b_interleaved does not have the same checks.

<a id="a502"></a>**A502** · held · direct_e2e · target `nnscaler/graph/schedule/predefined.py:sched_1f1b_interleaved` (`sched_1f1b_interleaved`)

> Two segments of different stages never share a step on the same device group

Notes: A non-round-robin layout is rejected by SchedulePlan's 'inserting confict' check

## nnscaler/graph/schedule/schedplan.py

<a id="a33"></a>**A33** · inconclusive · code_reading · target `nnscaler/graph/schedule/schedplan.py:SchedulePlan.validate` (`validate`)

> finish() checks that every (segment, microbatch) appears exactly once.

Notes: validate only checks dependencies and F/B/I/W pairing for blocks that exist; a microbatch missing entirely for a stage would not be rejected. The predefined schedulers tested always emit all microbatches.

<a id="a419"></a>**A419** · violated · code_reading · target `nnscaler/graph/schedule/schedplan.py:SchedulePlan.validate` (`validate`)

> Every forward segment is scheduled for every microbatch (and its backward if it has a mirror)

Notes: validate only checks pairs among the scheduled blocks. A segment that is never scheduled is not detected, so sched_1f1b_interleaved with m % n != 0 is accepted (known c6, 336aae3a).

## nnscaler/graph/segment.py

<a id="a25"></a>**A25** · held · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.multiref` (`multiref`)

> A multiref alias consumed by an op without a backward (mirror None) gets grad None and requires_grad False, so no consumer expects a gradient that is never produced.

Notes: c2 (no_grad consumer of a tied weight)

<a id="a43"></a>**A43** · held · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.create_segment` (`create_segment`)

> A tensor produced in a recompute group and consumed outside it (or a segment output) is a region output and is returned from recompute().

Notes: c2/c3 generated code returns the right outputs; ZeRO-3 name reassignments stay local to recompute().

<a id="a161"></a>**A161** · violated · disposable_script · target `nnscaler/graph/segment.py:IRSegment.multiref / graph.py:staging` (`multiref`)

> Every consumer registered for a tensor has that tensor in consumer.inputs().

Notes: insert registers consumers from iobjs() (kwargs included); multiref and staging then fail with ValueError tuple.index.

<a id="a187"></a>**A187** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.infer_grad` (`infer_grad`)

> If a forward op passes a grad-requiring tensor through at runtime, the IR gives it a gradient (consumer/producer) so that the adapters around it are differentiable

Notes: the ifexpr IRPyFunc is skipped; the generated adapter.all_gather/chunk are forward-only and the pipeline stage output gets no grad

<a id="a203"></a>**A203** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.infer_grad` (`infer_grad`)

> A tensor that requires grad and is consumed by an IRPyFunc which PyTorch differentiates gets a gradient in the IR.

Notes: consumer IRPyFunc -> itensor.grad=None; the producer Linear has no backward / reducer entry

<a id="a207"></a>**A207** · violated · disposable_script · target `nnscaler/graph/segment.py:IRSegment.infer_grad` (`infer_grad`)

> Every node whose output tensor needs grad at runtime is differentiable in the IR (not an IRPyFunc)

Notes: probes/probe_pyfunc.py: builtins.abs, _operator.abs/pos/isub/itruediv/ipow/imatmul/ifloordiv, builtins.max/min, builtins.dict/dict.get, and builtins.getattr on svd/aminmax all produce IRPyFunc nodes with requires_grad tensor outputs

<a id="a225"></a>**A225** · held · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.infer_grad` (`infer_grad`)

> Tensors produced or consumed by IRPyFunc get no gradient in the IR, even when the real op is differentiable.

Notes: This is why 'loss /= 4' leaves the model untrained and why a Parameter in 'h -= p' gets no update. It matches the known isub/itruediv finding.

<a id="a317"></a>**A317** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.multiref` (`multiref`)

> Every consumer returned for a tensor holds it in inputs()

Notes: consumers include kwargs (iobjs) -> ValueError in auto_multiref under pas_tp

<a id="a373"></a>**A373** · held · code_reading · target `nnscaler/graph/segment.py:multiref` (`multiref`)

> A multiref with in_output keeps the old name for the graph output and gives it grad (0,1), separate from the consumer alias

Notes: This separation is what turns the output grad into a pure backward input in end2end mode

<a id="a454"></a>**A454** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegment.infer_grad` (`infer_grad`)

> A tensor that requires grad and is consumed downstream gets a gradient in the IR even when an IRPyFunc produces it

Notes: only a warning; pipeline boundary loses the gradient silently

<a id="a522"></a>**A522** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegmentExpander._try_narrow_segment_ctensors` (`_try_narrow_segment_ctensors`)

> All ctensors of a narrowed stage input on one device are interchangeable (same indmap AND same grad presence), so cts[0] may represent them

Notes: a no-grad consumer (mirror None) is not merged by local_consumer_multiref and has grad None; if it comes first the per-device input loses its grad

<a id="a524"></a>**A524** · violated · direct_e2e · target `nnscaler/graph/segment.py:IRSegmentExpander.get_per_device_inout` (`get_per_device_inout`)

> Backward per-device IO is co-indexed with seg_bw.inputs()/outputs()

Notes: the assert catches it (compile failure instead of silently dropping the stage-0 gradient)

<a id="a545"></a>**A545** · held · code_reading · target `nnscaler/graph/segment.py:_try_narrow_segment_ptensors` (`_try_narrow_segment_ptensors`)

> On each device, all producers of a narrowed stage output share (indmap, valmap) and therefore grad presence (pts[0].grad is representative)

Notes: one producer instance per partition per device; infer_grad sets grads uniformly per ftensor; only same-device replicas could disagree

<a id="a546"></a>**A546** · violated · direct_e2e · target `nnscaler/graph/segment.py:_fw_get_per_device_inout` (`_fw_get_per_device_inout`)

> Every device of a segment consumes/produces a partition of each narrowed IO tensor

Notes: legacy plans with heterogeneous per-op device subsets in a stage hit 'Narrowing should preserve the device set'; such stages are otherwise rejected (nested adapter not differentiable)

<a id="a576"></a>**A576** · held · code_reading · target `nnscaler/graph/segment.py:IRSegmentExpander._try_narrow_segment_ptensors` (`_try_narrow_segment_ptensors`)

> Segment output narrowing refuses devices that hold more than one distinct partition.

Notes: len(set((indmap, valmap))) != 1 -> None; the ctensor side likewise checks for a unique indmap per device.

## nnscaler/graph/tracer/concrete_proxy.py

<a id="a570"></a>**A570** · held · direct_e2e · target `nnscaler/graph/tracer/concrete_proxy.py:ConcreteProxy.__len__` (`__len__`)

> len() of a tensor with a dynamic dim 0 stays a runtime value

Notes: len_scale is OK

<a id="a580"></a>**A580** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_proxy.py:ConcreteProxy.__index__` (`__index__`)

> An int proxy marked non-constant (Item output, mark_dynamic size) stays a graph value when used as a Python container index

Notes: list.__getitem__ calls __index__, which returns the traced int; function.GetItem's dynamic-index path for plain containers is never reached

<a id="a581"></a>**A581** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_proxy.py:ConcreteProxy.__hash__` (`__hash__`)

> A dict lookup keyed by a non-constant int is re-evaluated at runtime

Notes: hash(self.value) plus __bool__ in BINARY_SUBSCR give the traced entry

<a id="a595"></a>**A595** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_proxy.py:ConcreteUnpackIterProxy` (`ConcreteUnpackIterProxy`)

> Any root with __getitem__ can be iterated as root[0..len-1]

Notes: A dict root gives KeyError: 0

<a id="a605"></a>**A605** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_proxy.py:ConcreteProxy.__len__` (`__len__`)

> __len__ returns a concrete int only when the caller is unpacking *proxy at the user call site

Notes: C bisect called from _patch_run also gets concrete len (e1)

## nnscaler/graph/tracer/concrete_tracer.py

<a id="a236"></a>**A236** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:_retain_weight_consistency` (`_retain_weight_consistency`)

> Restoring proxied params uses names relative to the module being set

Notes: named_parameters() recurses, dotted names passed to setattr

<a id="a264"></a>**A264** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:ConcreteTracer.create_arg` (`create_arg`)

> A module Parameter passed as a plain argument to a traced op is emitted as get_attr of its qualified name.

Notes: Holds with the cpu strategy. Violated under cuda_run_cpu_offload on GPU: _place_tensors_to replaces the arg with a copy before create_arg.

<a id="a265"></a>**A265** · held · code_reading · target `nnscaler/graph/tracer/concrete_tracer.py:ConcreteTracer.is_leaf_module` (`is_leaf_module`)

> No call_module node is ever created, so CudaRunCpuOffloadStrategy.run_call_module is unreachable.

Notes: is_leaf_module always returns False.

<a id="a278"></a>**A278** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:create_arg` (`create_arg`)

> Every tensor stowed as a constant is truly constant across steps

Notes: no warning is issued (TODO in code); values derived from parameters/buffers or mutated tensors are frozen

<a id="a283"></a>**A283** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:ConcreteTracer.trace` (`trace`)

> Every module-state write in forward (buffer reassignment, .data assignment) appears as a node in the traced graph

Notes: Neither setattr on a Module nor on a ConcreteProxy produces a node. Only in-place ops / setitem are traced.

<a id="a284"></a>**A284** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:_retain_weight_consistency` (`_retain_weight_consistency`)

> After the trace, the user's module holds the pre-trace buffer values

Notes: proxy.value (the value after the dummy input) is written back and later saved in npbuffer.pt (c6)

<a id="a287"></a>**A287** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:create_arg` (`create_arg`)

> A stowed _tensor_constantN is never the target of an in-place op (otherwise it becomes cross-call state)

Notes: acc.add_(...) on an as_tensor temp is emitted as torch.Tensor.add_(self._tensor_constant0_39, ...) (c2)

<a id="a292"></a>**A292** · violated · disposable_script · target `nnscaler/graph/tracer/concrete_tracer.py:ConcreteTracer.trace` (`trace`)

> Traced module instances keep their __dict__ key set

Notes: bound 'forward' added to each submodule

<a id="a424"></a>**A424** · held · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:path_of_buffer` (not placed in the code)

> every read of a tied buffer (same object) becomes one IR tensor named by the first named_buffers() name

Notes: gencode has only b1_s for b1.s/b2.s when the tie survives .to(dtype)

<a id="a615"></a>**A615** · violated · direct_e2e · target `nnscaler/graph/tracer/concrete_tracer.py:ConcreteTracer._track_cache_wrapped_function` (`_track_cache_wrapped_function`)

> Memoised (lru_cache) functions never return a result traced for a different symbolic input

Notes: cache is only cleared after tracing; during tracing a value-equal proxy hits the cache

## nnscaler/graph/tracer/frame_utils.py

<a id="a594"></a>**A594** · violated · disposable_script · target `nnscaler/graph/tracer/frame_utils.py:get_instructions` (`get_instructions`)

> The instruction found by get_instructions(1) in ConcreteProxy protocol methods is the user bytecode that triggered the protocol call

Notes: For C-level callers inside patched code, the nearest Python frame is OperatorPatcherContext._patch_run at new_func(*args, **kwargs) (CALL_FUNCTION_EX)

## nnscaler/graph/tracer/function_patcher.py

<a id="a269"></a>**A269** · violated · disposable_script · target `nnscaler/graph/tracer/function_patcher.py:_PatchedFnSetAttrDelReusable` (`_PatchedFnSetAttrDelReusable`)

> After tracing, torch.autograd.Function.apply is restored to the original Python classmethod.

Notes: probe_apply.py: Fn.apply is <bound method Function.apply> before parallelize and <built-in method apply of FunctionMeta> after; setup_context then gets inputs without defaults.

<a id="a290"></a>**A290** · violated · disposable_script · target `nnscaler/graph/tracer/function_patcher.py:FunctionPatcher.__exit__` (`__exit__`)

> After parallelize every patched namespace/class dict is identical (`is`, same key set) to before

Notes: Function.apply deleted (known), nn.Module.__getattribute__ added

<a id="a291"></a>**A291** · held · disposable_script · target `nnscaler/graph/tracer/function_patcher.py:FunctionPatcher.__exit__` (`__exit__`)

> A trace that raises reverts all patches

Notes: except per-instance forward entries

<a id="a297"></a>**A297** · violated · disposable_script · target `nnscaler/graph/tracer/function_patcher.py:FunctionPatcher.__exit__` (`__exit__`)

> After tracing, every patched class attribute is restored to its original descriptor

Notes: A staticmethod becomes a plain function on rank 0 (known getattr-vs-__dict__ root cause)

## nnscaler/graph/tracer/metadata.py

<a id="a229"></a>**A229** · violated · disposable_script · target `nnscaler/graph/tracer/metadata.py:extract_metadata` (`extract_metadata`)

> tensor_meta of a node whose value is a user typing.NamedTuple contains TensorMetadata, not raw tensors or ConcreteProxy

Notes: For the register_op output the meta is HeadOut(raw tensors); for the forward output it is ConcreteProxy. This leads to compile-time failures (TypeError / PicklingError / misleading 'Loss can only be scalar tensor')

## nnscaler/graph/tracer/operator_patcher.py

<a id="a144"></a>**A144** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> A patched function behaves like the original for every call, including calls that rely on default arguments (__defaults__/__kwdefaults__ preserved).

Notes: The new function is compiled from the AST and exec'd in globals plus closure; default expressions are evaluated again there and the original values are dropped. Since scw, this covers lambdas too.

<a id="a153"></a>**A153** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:SuperTransformer.visit_Call` (`visit_Call`)

> super(self.__class__, self) is equivalent to zero-arg super() inside the defining class's method

Notes: Only true when type(self) is the defining class; closure_dict already holds __class__, so super(__class__, self) would be correct

<a id="a154"></a>**A154** · violated · disposable_script · target `nnscaler/graph/tracer/operator_patcher.py:OperatorPatcher.patch_func_helper` (`patch_func_helper`)

> the rebuilt function computes the same value as the original function object

Notes: Name-call decorators are re-applied inside the already-applied wrapper (gencode shows two muls)

<a id="a155"></a>**A155** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:OperatorPatcher.patch_func_helper` (`patch_func_helper`)

> the function source rebuilt at module level compiles under the same compiler flags/scopes as the original

Notes: nonlocal -> SyntaxError; from __future__ import annotations lost -> NameError

<a id="a156"></a>**A156** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:OperatorPatcher.patch_func_helper` (`patch_func_helper`)

> global reads in the rebuilt function see the live module globals

Notes: exec uses a dict copy of __globals__ taken at patch time

<a id="a188"></a>**A188** · held · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:visit_IfExp` (`visit_IfExp`)

> The ifexpr rewrite of a call-free IfExp equals the IfExp when both branches are side-effect-free

Notes: values match in dp; the walrus counterexample is a documented side effect

<a id="a189"></a>**A189** · held · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:visit_UnaryOp/visit_Compare` (`visit_UnaryOp`, `visit_Compare`)

> not/in on data-dependent proxies stay evaluated at runtime (not folded)

Notes: _operator.not_/contains emitted in the gencode

<a id="a542"></a>**A542** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:SuperTransformer` (`SuperTransformer`)

> super() inside a method body is equivalent to super(self.__class__, self)

Notes: Only holds when type(self) is the class that defines the method; for an instance of a subclass the MRO lookup starts too early (caseE wrong values, caseD recursion)

<a id="a543"></a>**A543** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> Any FunctionType with a non-torch __module__ can be recompiled at module level, with its closure cells passed as globals

Notes: Closures that declare nonlocal (functools.singledispatch dispatch) fail to compile with SyntaxError

<a id="a544"></a>**A544** · held · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> Rebuilding torch.utils._contextlib decorate_context / generator_context keeps the grad mode of the traced ops

Notes: caseA ok on fixall

<a id="a557"></a>**A557** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> A closure variable read by a rebuilt function equals the live cell value at the moment of the read (not at the moment of the call).

Notes: gen_closure / nonlocal_setter

<a id="a558"></a>**A558** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> Re-exec'ing a def at module scope preserves its default argument values and scoping (nonlocal, class-body names).

Notes: default_* cases, nonlocal_patched

<a id="a559"></a>**A559** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> Every closure cell is non-empty when a nested function is called.

Notes: empty_cell: ValueError Cell is empty (oracle REJECT)

<a id="a561"></a>**A561** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> The rebuilt function's parameters keep the caller's values (injected helper names do not collide with user names).

Notes: shadow_contains

<a id="a606"></a>**A606** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:patch_func_helper` (`patch_func_helper`)

> every user-level Python code executed during tracing is operator-patched (in/not/is rewritten)

Notes: class __init__ reached via type.__call__ is not patched (e2 vs e2c)

<a id="a614"></a>**A614** · violated · direct_e2e · target `nnscaler/graph/tracer/operator_patcher.py:OperatorPatcher.patch_func_helper` (`patch_func_helper`)

> Every user Python code reachable from forward is executed in its patched form (not/is/in rewritten, nested calls via patch_run)

Notes: dataclass __post_init__ and functools.partial targets run unpatched

## nnscaler/graph/tracer/torch_fx_patcher.py

<a id="a197"></a>**A197** · violated · direct_e2e · target `nnscaler/graph/tracer/torch_fx_patcher.py:is_impure` (not placed in the code)

> Mutating call_methods on non-tensor containers (dict.update) survive DCE

Notes: only methods ending in '_' are impure; c2

<a id="a209"></a>**A209** · held · direct_e2e · target `nnscaler/graph/tracer/torch_fx_patcher.py:is_impure` (not placed in the code)

> A call_method ending in '_' whose result is unused (h.view(-1).mul_(2)) is kept by DCE

Notes: dp_sweep is OK on fixall

<a id="a277"></a>**A277** · held · direct_e2e · target `nnscaler/graph/tracer/torch_fx_patcher.py:copy_attr` (not placed in the code)

> Stowed _tensor_constantN (set with setattr, not register_buffer) become non-persistent buffers in the GraphModule, so the parser marks them persistent=False

Notes: gencode shows persistent=False; explains why the non-grad variant is silent while the requires_grad variant (as_param) fails at load

<a id="a306"></a>**A306** · violated · direct_e2e · target `nnscaler/graph/tracer/torch_fx_patcher.py:is_impure` (not placed in the code)

> Every call_function node that mutates a tensor argument is treated as impure, so DCE keeps it.

Notes: Calls with out= are not impure; the torch.mv(out=self.v) node is erased (c1, c5).

## nnscaler/graph/tracer/trace_strategy.py

<a id="a146"></a>**A146** · held · code_reading · target `nnscaler/graph/tracer/trace_strategy.py:_place_tensors_to` (`_place_tensors_to`)

> Moving inputs to the trace device keeps mark_dynamic dims (fix #1).

Notes: main already applies copy_dynamic, so scw makes no change here.

<a id="a257"></a>**A257** · held · direct_e2e · target `nnscaler/graph/tracer/trace_strategy.py:MetaStrategy` (`MetaStrategy`)

> The meta trace leaves the user's module state untouched.

Notes: c3 OK

<a id="a266"></a>**A266** · held · direct_e2e · target `nnscaler/graph/tracer/trace_strategy.py:CudaRunCpuOffloadStrategy.run_call_method` (`run_call_method`)

> On GPU, in-place ops on root buffers during the trace do not mutate the user's module.

Notes: The g1 EMA control is OK on every base.

<a id="a289"></a>**A289** · inconclusive · code_reading · target `nnscaler/graph/tracer/trace_strategy.py:CudaRunCpuOffloadStrategy` (`CudaRunCpuOffloadStrategy`)

> The default trace strategy runs in-place ops on copies so that module state is not mutated by the trace

Notes: It holds on GPU (x.to('cuda') copies) but not under the CPU shim, where the same tensor is returned; so on CPU the default strategy shows the known trace-mutation/npbuffer snapshot issue

<a id="a462"></a>**A462** · inconclusive · code_reading · target `nnscaler/graph/tracer/trace_strategy.py:CudaRunCpuOffloadStrategy` (`CudaRunCpuOffloadStrategy`)

> Under cuda_run_cpu_offload on a real GPU, function and method in-place writes go to a CUDA copy (x.to('cuda')), so only call_module (mod.cuda()/mod.cpu()) leaks.

Notes: In CPU mode .cuda is redirected, so every strategy leaks; the harness uses trace_strategy='cpu', a documented option.

<a id="a477"></a>**A477** · violated · direct_e2e · target `nnscaler/graph/tracer/trace_strategy.py:CudaRunCpuOffloadStrategy` (`CudaRunCpuOffloadStrategy`)

> The trace executes the forward with the same values as eager, including module state written in place earlier in the same forward.

Notes: In-place writes to buffers land on CUDA copies; later get_attr reads see the pre-write CPU values.

<a id="a484"></a>**A484** · held · direct_e2e · target `nnscaler/graph/tracer/trace_strategy.py:CudaRunCpuOffloadStrategy` (`CudaRunCpuOffloadStrategy`)

> A Python float computed in the trace from a buffer (1/float(nbt)) reaches the generated code as a runtime value, not as a traced constant.

Notes: bn_nbt_gpu OK on GPU under offload.

## nnscaler/graph/tracer/wrap_utils.py

<a id="a285"></a>**A285** · held · code_reading · target `nnscaler/graph/tracer/wrap_utils.py:create_wrapped_module_getattribute` (`create_wrapped_module_getattribute`)

> Each read of a registered parameter/buffer gives a fresh get_attr proxy of the current value

Notes: This is why a .data = assignment on an earlier proxy is invisible to later reads (c5)

<a id="a286"></a>**A286** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:module_getattribute_wrapper` (`module_getattribute_wrapper`)

> A tensor attribute that aliases (views) a registered buffer is resolved to that buffer's IR tensor, not to a separate attribute

Notes: Only identity (id in path_of_buffer) is checked; views go through tensor_attrs and become separate non-persistent buffers (c5)

<a id="a293"></a>**A293** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:create_wrapped_module_getattribute` (`create_wrapped_module_getattribute`)

> Attribute reads during tracing follow type(mod).__mro__ like eager Python

Notes: c3

<a id="a294"></a>**A294** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:torch_assert_wrapper` (`torch_assert_wrapper`)

> The torch._assert patch behaves like torch._assert

Notes: c1

<a id="a295"></a>**A295** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:autowrap_check` (`autowrap_check`)

> Every callable in a module __dict__ is hashable

Notes: c2

<a id="a301"></a>**A301** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:module_getattribute_wrapper` (`module_getattribute_wrapper`)

> A plain-attribute tensor that aliases a parameter's storage keeps aliasing it in the parallel module.

Notes: The detached alias becomes an independent non-persistent buffer snapshot.

<a id="a467"></a>**A467** · held · code_reading · target `nnscaler/graph/tracer/wrap_utils.py` (not placed in the code)

> Every function in operator/math/torch/F is traced as a leaf, so any one that mapping.py does not map becomes an IRPyFunc or an unknown op

Notes: The unmapped operator.* (isub, ipow, pos, imatmul, ...) all fall into the already-reported IRPyFunc grad-drop root cause

<a id="a509"></a>**A509** · held · code_reading · target `nnscaler/graph/tracer/wrap_utils.py + parser.py:_parse_prim_get_attr_node` (not placed in the code)

> Every self.ema access is a new get_attr node, and all of them map to the same buffer IRFullTensor, so the re-read has no producer edge from the in-place update

Notes: frame.get_attr_var(concrete_value) reuses the tensor; _rewrite_inplace_ops redirects only the users of the mul_'s own get_attr node

<a id="a560"></a>**A560** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:map_wrapper_clz` (`map_wrapper_clz`)

> The traced map keeps Python's lazy iterator semantics.

Notes: map_lazy, map_next

<a id="a568"></a>**A568** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:enumerate_wrapper_clz.__new__` (`__new__`)

> The values enumerate yields during tracing stay traced (proxies) whenever the same values would stay traced under plain iteration

Notes: int proxies (dynamic sizes, .item() results) come out as Python ints and are emitted as literals

<a id="a569"></a>**A569** · violated · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:torch_assert_wrapper` (`torch_assert_wrapper`)

> The torch._assert replacement accepts the torch._assert(condition, message) signature and behaves like an assert

Notes: It returns isinstance(condition, message), which raises TypeError for any str message and never checks the condition

<a id="a582"></a>**A582** · held · direct_e2e · target `nnscaler/graph/tracer/wrap_utils.py:module_getattribute_wrapper` (`module_getattribute_wrapper`)

> List attributes of a module are traced as get_attr, so indexing them with a dynamic int is runtime

Notes: item_attr_list OK

## nnscaler/ir/adapter/prim.py

<a id="a102"></a>**A102** · violated · direct_e2e · target `nnscaler/ir/adapter/prim.py:VChunkPrim` (`VChunkPrim`)

> Every adapter primitive signature emitted by codegen exists in nnscaler.runtime.adapter.

Notes: nnscaler.runtime.adapter.vchunk is missing (FIXME in the source).

<a id="a441"></a>**A441** · held · direct_e2e · target `nnscaler/ir/adapter/prim.py:SelectPrim.__init__` (`__init__`)

> For every dynamic dim, the select indmap is a rational triple or slice(None), never a static slice computed from the traced size

Notes: checked in the gencode of c1, c4 and c5

<a id="a572"></a>**A572** · violated · direct_e2e · target `nnscaler/ir/adapter/prim.py:dynamic_shape_template` (`dynamic_shape_template`)

> A tensor whose runtime length follows the dynamic batch gets a dynamic shape template on a pipeline move

Notes: when its dim track comes from a constant-marked IRPyFunc output

<a id="a577"></a>**A577** · held · direct_e2e · target `nnscaler/ir/adapter/prim.py:SelectPrim.__init__` (`__init__`)

> A dim sliced with literal slice(s, e) is constant at runtime

Notes: Only violated through the known case-3 kwargs constness; dynamic dims got rational (num_s, num_e, denom) slices in caseA

## nnscaler/ir/cten.py

<a id="a219"></a>**A219** · violated · code_reading · target `nnscaler/ir/cten.py:IRCell.iobjs vs inputs` (`iobjs`)

> Every pass that treats a tensor as consumed by a node uses the same view (iobjs, which includes kwargs).

Notes: segment consumers, infer_grad and value_tracker use iobjs(). lifecycle, _init_attributes, the emit_fnode kwargs prefix, segment.multiref and graph.staging use inputs() only.

<a id="a490"></a>**A490** · held · direct_e2e · target `nnscaler/ir/cten.py:IRCell.iobjs` (`iobjs`)

> IRObjects inside IRExpr kwargs count as op inputs for adapter generation (cross-stage move)

Notes: c3: move_object of h to stage 1

## nnscaler/parallel.py

<a id="a30"></a>**A30** · violated · disposable_script · target `nnscaler/parallel.py:build_optimizer` (`build_optimizer`)

> The non-parallel-module reducer honours the ZeRO options of the compute_config passed to build_optimizer

Notes: zero_param_level_sharding is not forwarded to Reducer(...) (reducer_config dict lacks it)

<a id="a61"></a>**A61** · violated · disposable_script · target `nnscaler/parallel.py:_gencode` (`_gencode`)

> Tracing leaves the module's parameters and buffers unchanged.

Notes: BatchNorm stats and EMA buffers are advanced by the dummy forward on rank 0 only.

<a id="a71"></a>**A71** · held · disposable_script · target `nnscaler/parallel.py:build_optimizer._clip_gnorm` (`_clip_gnorm`)

> Sum over the world of the npp opt-param grad norms^2 equals zero_ngroups*plan_ngpus*||g_npp||^2 (padding grads are zero), also with param-level padding

Notes: 4 and 8 ranks, zero_ngroups 1/2, element and param-level

<a id="a72"></a>**A72** · violated · disposable_script · target `nnscaler/parallel.py:build_optimizer` (`build_optimizer`)

> The npp reducer is only built when at least one trainable npp parameter exists

Notes: guard uses m.parameters(False) (includes frozen) while add_param loop uses requires_grad params only -> empty reducer -> AssertionError

<a id="a149"></a>**A149** · held · disposable_script · target `nnscaler/parallel.py:merge_state_dicts` (`merge_state_dicts`)

> merged optimizer state is indexed by module.parameters() order of the composite (root params first) and contains every original param incl. inactive-module params

Notes: initial mismatch was a probe ordering bug

<a id="a176"></a>**A176** · held · disposable_script · target `nnscaler/parallel.py:_sync_shard_grad` (`_sync_shard_grad`)

> A scale unit that skipped a module still joins its reducer collectives (activity MAX), so its zero grads are summed in; when every rank skipped it, grads stay None

Notes: Adam step counts of encoder params equal the reference after an all-skip step

<a id="a179"></a>**A179** · held · direct_e2e · target `nnscaler/parallel.py:_construct_optim_state_zero` (`_construct_optim_state_zero`)

> Target-side ZeRO-1 bucket state is built from local reducers only, so it is consistent per rank

Notes: a3: no state or loss mismatch after load

<a id="a200"></a>**A200** · violated · code_reading · target `nnscaler/parallel.py:_check_zero3_schedule` (`_check_zero3_schedule`)

> Every ZeRO-3 plan that parallelize accepts has rank-consistent collective sequences on each zero subgroup.

Notes: Only the FBW actions of graph.sched are checked; graph.sched is None for non-staged plans.

<a id="a237"></a>**A237** · violated · disposable_script · target `nnscaler/parallel.py:parallelize` (`parallelize`)

> Tracing does not change the module state and the parallel module starts from the module's state

Notes: only for trace_strategy cpu/cuda; default strategy copies

<a id="a300"></a>**A300** · violated · disposable_script · target `nnscaler/parallel.py:merge_state_dicts + load_merged_state_dict` (`merge_state_dicts`, `load_merged_state_dict`)

> load_merged_state_dict(pm, merge_state_dicts(pm states)) round-trips for any accepted module.

Notes: merge filters by origin_state_dict_names (drops dec_w), while load requires every generated parameter.

<a id="a321"></a>**A321** · violated · direct_e2e · target `nnscaler/parallel.py:_construct_optim_state_zero` (`_construct_optim_state_zero`)

> All original params placed in one ZeRO-1 bucket have the same optimizer 'step' in the loaded state

Notes: reducer_none_grad or eager history gives per-param steps; the loader silently uses the first param's step

<a id="a339"></a>**A339** · violated · disposable_script · target `nnscaler/parallel.py:parallelize` (`parallelize`)

> parallelize does not mutate the user's module instance's buffers

Notes: rank 0 instance: gain 0.5, num_batches_tracked 1 after parallelize; ranks != 0 untouched

<a id="a360"></a>**A360** · held · code_reading · target `nnscaler/parallel.py:build_optimizer._patched_zero_grad` (`_patched_zero_grad`)

> optimizer.zero_grad() clears every parameter grad of the parallel module, including non-reducer ones.

Notes: orig_zero_grad covers all params returned by get_opt_params.

<a id="a369"></a>**A369** · held · code_reading · target `nnscaler/parallel.py:build_optimizer/_local_parameters` (`build_optimizer`, `_local_parameters`)

> The no-ZeRO optimizer param order (named_modules then _parameters, deduped, trainable only) matches the state_dict order of the non-parallel keys filtered by named_parameters requires_grad.

Notes: Both are pre-order traversals; tied names are removed by the named_parameters dedup

<a id="a370"></a>**A370** · violated · direct_e2e · target `nnscaler/parallel.py:_construct_optim_state_zero` (`_construct_optim_state_zero`)

> Every checkpoint from an accepted plan can be resumed under a ZeRO-1 plan.

Notes: Not if a non-parallel trainable param has no Adam state (pure-TP source, no reducer, unused param)

<a id="a378"></a>**A378** · violated · disposable_script · target `nnscaler/parallel.py:build_optimizer` (`build_optimizer`)

> The non-parallel-module Reducer uses the same ZeRO settings as compute_config, including zero_param_level_sharding

Notes: reducer_config omits zero_param_level_sharding, so Reducer defaults it to False

<a id="a387"></a>**A387** · violated · disposable_script · target `nnscaler/parallel.py:build_optimizer` (`build_optimizer`)

> Every zero subgroup the non-parallel Reducer needs already exists in DeviceGroup when build_optimizer runs.

Notes: Holds when the parallel module uses the same ZeRO grouping, or when plan_ngpus == 1. Violated with plan_ngpus 2 and a different ZeRO config passed to build_optimizer.

<a id="a388"></a>**A388** · violated · disposable_script · target `nnscaler/parallel.py:_clip_gnorm` (`_clip_gnorm`)

> clip_gnorm works with float64 params.

Notes: gnorm.calcuate_gnorm uses torch.norm(dtype=float32) and raises on Double. A previous task already filed this as a dead end (hybrid optimizer fp64), so I did not pursue it.

<a id="a402"></a>**A402** · violated · disposable_script · target `nnscaler/parallel.py:_gencode` (`_gencode`)

> Tracing does not change the module passed to parallelize

Notes: trace_strategy cpu (and cuda_run_cpu_offload in CPU mode) runs in-place param writes on the real tensors of rank 0's instance; meta does not

<a id="a418"></a>**A418** · violated · disposable_script · target `nnscaler/parallel.py:merge_state_dicts` (`merge_state_dicts`)

> Every key of the original module's state_dict appears in the merged state dict (aliases resolved via origin_shared_param_names)

Notes: get_shared_params only sees state_dict keys, so a non-persistent alias name chosen as orig_name is never resolved

<a id="a427"></a>**A427** · violated · code_reading · target `nnscaler/parallel.py:_extract_new_state` (`_extract_new_state`)

> dist_param_map['_'.join(local_name.split('_')[:-1])] equals fullmap[local_name].orig_name for every local parameter.

Notes: This breaks under the lin.weight/lin_weight collision, but no public path gets this far: the model-load missing-key check raises first.

<a id="a428"></a>**A428** · held · disposable_script · target `nnscaler/parallel.py:load_merged_state_dict_from_rank` (`load_merged_state_dict_from_rank`)

> Loading through the _pack/_unpack stub on the source rank gives the same per-rank model and optimizer state as load_merged_state_dict.

Notes: Checked on 8 source/target plan pairs including ZeRO-1 and ZeRO-3.

<a id="a449"></a>**A449** · violated · disposable_script · target `nnscaler/parallel.py:_gen_graph` (`_gen_graph`)

> Compiling a module does not change the module's state (buffers) nor the initial state of the parallel module

Notes: dummy forward updates BN stats / in-place buffers

<a id="a452"></a>**A452** · violated · disposable_script · target `nnscaler/parallel.py:_gencode` (`_gencode`)

> the graph traced at compile time and the tensors initialized at runtime describe one construction of the model

Notes: trace 'cpu' uses eager RNG, runtime uses capture seeds; meta trace on GPU uses CPU fallback vs CUDA replay

<a id="a459"></a>**A459** · violated · disposable_script · target `nnscaler/parallel.py:_gen_graph` (`_gen_graph`)

> Tracing must not change the module's parameters, persistent buffers or non-persistent buffers.

Notes: Params (in-place .data writes), BatchNorm stats and non-persistent buffers are all changed by the single dummy forward.

<a id="a464"></a>**A464** · violated · disposable_script · target `nnscaler/parallel.py:_prepare_and_check_reusable` (`_prepare_and_check_reusable`)

> When FULL to SHARD graph reuse is allowed, resuming with init_params=False reproduces the non-persistent buffers used during FULL training.

Notes: npbuffer.pt is cleaned for shard; the capture regenerates the buffer with per-op seeds.

<a id="a536"></a>**A536** · held · disposable_script · target `nnscaler/parallel.py:trimmed_broadcast_merged_state_dict` (`trimmed_broadcast_merged_state_dict`)

> For every dst rank, the trimmed dict sent by src equals what load_merged_state_dict would trim locally, including inactive ranks with empty ParallelModule dicts

Notes: continued trajectory matched in 15 configs

<a id="a538"></a>**A538** · inconclusive · disposable_script · target `nnscaler/parallel.py:_send_trimmed_opt_state_dict` (`_send_trimmed_opt_state_dict`)

> All 'step' states of a (hybrid) optimizer share one dtype/shape so they can be stacked

Notes: fused/unfused Adam mix under float64 default dtype hung

<a id="a563"></a>**A563** · violated · direct_e2e · target `nnscaler/parallel.py:_get_parallel_module_state_dict_info` (`_get_parallel_module_state_dict_info`)

> Non-parallel-module state is identical in every rank file being merged (comment: 'here we assume values from all ranks are the same').

Notes: Not checked. The last (stale) file wins silently.

<a id="a564"></a>**A564** · violated · direct_e2e · target `nnscaler/parallel.py:_get_parallel_module_state_dict_info` (`_get_parallel_module_state_dict_info`)

> Every rank file has the same module_dedup_group_size as rank 0's (the list is sized by the first file).

Notes: Mixed-plan files give IndexError instead of a clear error (tp and ZeRO-3 shrink).

<a id="a567"></a>**A567** · held · direct_e2e · target `nnscaler/parallel.py:_get_parallel_module_state_dict_info` (`_get_parallel_module_state_dict_info`)

> Rank files with rank >= module_dedup_group_size contribute no parallel-module state (so stale replicas of the first scale unit are ignored).

Notes: tp plan_ngpus 2, 4->2->2->4 ranks: resumed weights and Adam state exact.

<a id="a583"></a>**A583** · held · disposable_script · target `nnscaler/parallel.py:build_optimizer` (`build_optimizer`)

> Optimizer state layout (opt_module_locs / configs) is per module, so mixed per-module use_zero levels merge and reload correctly

Notes: 12 mixed configs incl. lifecycles

<a id="a584"></a>**A584** · violated · disposable_script · target `nnscaler/parallel.py:build_optimizer._local_parameters` (`_local_parameters`)

> Only trainable parameters reach the optimizer

Notes: ZeRO bucket flat params of a frozen-after-parallelize ParallelModule stay requires_grad=True and get zero grads

<a id="a592"></a>**A592** · violated · disposable_script · target `nnscaler/parallel.py:_trim_optimizer_merged_state_dict` (`_trim_optimizer_merged_state_dict`)

> States produced for a ParallelModule are only placed within its own optimizer location [offset, offset+count).

Notes: count=0 for a PM frozen as a whole, but its states are written at new_cur+idx (named_parameters positions) and collide with the next module.

<a id="a593"></a>**A593** · violated · code_reading · target `nnscaler/parallel.py:_construct_optim_state_nonzero` (`_construct_optim_state_nonzero`)

> Returned state indices follow the optimizer's local param order (trainable params only).

Notes: indices are enumerate(module.named_parameters()) incl. params frozen after parallelize.

<a id="a604"></a>**A604** · held · disposable_script · target `nnscaler/parallel.py:_trim_optimizer_merged_state_dict (npp branch)` (`_trim_optimizer_merged_state_dict`)

> After removing non_parallel_param_locs and appending them at start_idx = sum(PM origin param counts), the PM slots are contiguous and the npp states line up with the NonParallelModule's origin_param_names.

Notes: mid's state is restored correctly when the source and target freezing of non-parallel params agree.

## nnscaler/policies/fn_plan.py

<a id="a51"></a>**A51** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> In a pass-through stage, a staging identity's input is consumed only by that identity, so overwriting tensor_splits[input][stage] with {'rn'} loses no consumer layout

Notes: c6 (skip over 3 stages) OK

<a id="a52"></a>**A52** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A parameter shared by two stages with one partitioned layout (no replicated use) needs no multiref; gen_weight synchronises the shards across stages

Notes: c3 (colocated VPP) and c7 (different ranks) OK

<a id="a54"></a>**A54** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:_duplicate_dataloader_index_ops_per_stage` (`_duplicate_dataloader_index_ops_per_stage`)

> getitem copies inserted at stage_starts[stage] come before every consumer in that stage and keep each stage contiguous

Notes: c1/c6 read data['x'] in several stages

<a id="a84"></a>**A84** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> With default options fn never leaves a param shared across non-colocated stages (multiref inserted)

Notes: only replicated ('rr'/'rn') uses trigger multiref; identical TP layouts across stages keep the param -> PP case d reducer

<a id="a87"></a>**A87** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A buffer modified in place in an earlier pipeline stage is seen with its updated value by later stages that read it.

Notes: Stage 1 reads its own never-updated copy.

<a id="a89"></a>**A89** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> Per-stage replicas of a shared param stay identical because only the grad reducer + optimizer update them

Notes: pipeline_multiref_replicated_params=False + in-forward write in one stage

<a id="a91"></a>**A91** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A buffer mutated in one pipeline stage is either owned by one stage or synchronised to every stage that reads it

Notes: each stage registers its own copy; bn_shared/ema_s1_to_s0

<a id="a120"></a>**A120** · held · disposable_script · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> Nodes that fn inserts itself (staging identities, segment-output identities, aux detaches, dataloader index copies) lie at a stage boundary or inherit the recompute_id of the op at their position, so groups stay contiguous

Notes: probe2 (pp, pp x tp2): 1 checkpoint on the stage-1 ranks

<a id="a124"></a>**A124** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> With pipeline_multiref_replicated_params=None, params shared by stages on different pp ranks are multiref'd, so no reducer spans ranks that run different stages.

Notes: c2b is OK on scw/fixall

<a id="a248"></a>**A248** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> Every in-place write to a parameter is executed on the device/stage that owns the parameter

Notes: shared-param multiref keeps the param only in the first stage; stage-1 writes go to the moved copy

<a id="a258"></a>**A258** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> Keeping a colocated shared parameter local (no multiref) gives the same values as the multiref path for any model nnScaler accepts

Notes: Equivalent only without forward-time in-place writes. The interleaved schedule reorders stages across microbatches (b_fn4_start_mul vs b2_fn4_start_mul_mref)

<a id="a259"></a>**A259** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> In the colocated path an in-place write to the shared parameter reaches the attribute that the other stage reads

Notes: c_fn2_pp1_end_data_m1 OK; gencode writes self.emb_weight_* directly

<a id="a271"></a>**A271** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A buffer shared by colocated stages is a single local attribute (not a moved copy) in the generated code.

Notes: gencode0 of c1: self.ema_55 is used by segment35 (stage 0) and segment45 (stage 2).

<a id="a396"></a>**A396** · held · disposable_script · target `nnscaler/policies/fn_plan.py:_pp_detach_aux_outputs` (`_pp_detach_aux_outputs`)

> After the fn pipeline pass, no graph output other than the loss requires grad, and every loss-dependent use stays differentiable

Notes: Training and returned values are exact for every yaml variant tested, including duplicate and nested outputs and 4 stages

<a id="a415"></a>**A415** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A buffer with different splits among its consumers is multiref'd, so it has a single attribute

Notes: c1 gencode

<a id="a474"></a>**A474** · violated · direct_e2e · target `nnscaler/policies/fn_plan.py:_duplicate_dataloader_index_ops_per_stage` (`_duplicate_dataloader_index_ops_per_stage`)

> A getitem/dict.get on a dataloader output gives the same value in any stage it is recomputed in (the lookup is pure, and the batch is never written before it)

Notes: Fails after any in-place write to the looked-up tensor in an earlier stage (mul_, sub_.div_, clamp_, masked_fill_)

<a id="a475"></a>**A475** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:_is_sinkable` (`_is_sinkable`)

> A lookup with a pre_hook/post_hook is never cloned

Notes: c2_ctrl_hook keeps the lookup in stage 0 and moves its value

<a id="a494"></a>**A494** · held · code_reading · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> Pipeline stage ids in OpPlans are non-decreasing in op order (a later stage never writes something an earlier stage reads afterwards)

Notes: fn_plan.py:973 raises ValueError on non-continuous stage ids

<a id="a510"></a>**A510** · held · direct_e2e · target `nnscaler/policies/fn_plan.py:fn` (`fn`)

> A buffer consumed with different partitions (replicated update, split reader) gets a multiref in fn, so both consumers see one live tensor

Notes: c3 gencode shows the 'fn activation' multiref + chunk view

## nnscaler/policies/legacy.py

<a id="a92"></a>**A92** · violated · direct_e2e · target `nnscaler/policies/legacy.py:auto_multiref` (`auto_multiref`)

> A multiref'd buffer alias sent to a later stage never receives in-place writes there (writes would be lost)

Notes: pp_ema_s1_to_s0 / pp_bn_shared: stage-1 mul_/batch_norm write the received copy

<a id="a168"></a>**A168** · held · direct_e2e · target `nnscaler/policies/legacy.py:pas_tp` (`pas_tp`)

> tp never partitions a dynamic dim (seq or batch) of created or derived tensors

Notes: No 'not divisible' error or mismatch in c1, c2 and c4 under tp with odd seq 3/5

<a id="a235"></a>**A235** · violated · direct_e2e · target `nnscaler/policies/legacy.py:pas_hybrid` (`pas_hybrid`)

> Every in-place write on a buffer is executed on the device(s) that own the buffer

Notes: pp: owner is the stage of the first consumer; later-stage in-place writes go to moved copies

<a id="a397"></a>**A397** · held · disposable_script · target `nnscaler/policies/legacy.py:pas_hybrid` (`pas_hybrid`)

> Pipeline outputs that do not require grad are returned per microbatch on every rank with the eager value

Notes: pp, pp4 and hybrid with nmicros 2/4, train_step and infer_step

<a id="a466"></a>**A466** · violated · disposable_script · target `nnscaler/policies/legacy.py:pas_hybrid + replicated IRDataOperation` (`pas_hybrid`)

> Every stage's view of a dataloader output equals the single-device value at the point it is read (in-place writes in earlier stages are visible)

Notes: Stage 1 reads its own unmodified data dict; stage 0's mul_ write is not propagated

<a id="a480"></a>**A480** · violated · disposable_script · target `nnscaler/policies/legacy.py:auto_multiref` (`auto_multiref`)

> Stage outputs produced by auto_multiref on a buffer are fresh tensors, not module state.

Notes: gencode: ema_98, ema_99 = multiref(self.ema_52, times=2); ema_99 is returned and sent

<a id="a498"></a>**A498** · held · direct_e2e · target `nnscaler/policies/legacy.py:pas_hybrid` (`pas_hybrid`)

> A tensor from stage s to stage s+2 is routed through stage s+1 (identity), never directly between colocated stages

Notes: c2 gencode: ema goes 0->2 by move, then through a stage-1 identity

## nnscaler/policies/yaml/policy.py

<a id="a53"></a>**A53** · held · direct_e2e · target `nnscaler/policies/yaml/policy.py:_OutputPartition.resolve` (`resolve`)

> An output partition index len(inputs)+o put into op_partition_map does not break the input split bookkeeping

Notes: c7 OK

## nnscaler/runtime/_patch_torch_pipelining_backend.py

<a id="a44"></a>**A44** · held · direct_e2e · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:get_param_groups` (`get_param_groups`)

> Every path from a stage parameter to a stage output either crosses a node of the input closure (an intermediate) or ends at an output outside the input closure (a direct group). So the W pass reaches every parameter contribution exactly once.

Notes: Argued from the closure definitions (a direct node can never be a descendant-to-input node). Confirmed by cases c1/c4/c5/c6 on fixall.

<a id="a45"></a>**A45** · held · direct_e2e · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_weight` (`stage_backward_weight`)

> When the W pass enters at several intermediates, the clamp pre-hooks stop a gradient from being counted twice, while direct (unclamped) nodes still sum their seed with the gradient from upstream intermediates.

Notes: c1 has a direct sigmoid(p) path plus several Linears in one stage; fixall matches the reference.

<a id="a145"></a>**A145** · held · code_reading · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_input` (`stage_backward_input`)

> Nodes of a direct (input-independent) stage output are disjoint from inputs_closure, so a direct param group never counts a closure intermediate twice.

Notes: If out_fn depends on nothing that depends on the inputs, neither do its next_functions. Shared weight-side nodes are possible, though, which matters for per-group retain_graph=False on scw.

<a id="a263"></a>**A263** · held · direct_e2e · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_weight` (`stage_backward_weight`)

> A CopySlices node (in-place view write with a parameter factor) as an FBW intermediate gives the same dW as a full backward

Notes: p2_pmul_lin, p3, p3_zb OK

<a id="a304"></a>**A304** · held · code_reading · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_input` (`stage_backward_input`)

> On fixall the outputs are detached in place only when no weight backward is pending (param_groups empty)

Notes: On main the unconditional detach_ breaks recompute regions (KNOWN_FIXED, recomp case)

<a id="a432"></a>**A432** · held · direct_e2e · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_weight` (`stage_backward_weight`)

> W does not write in place into any tensor that I returned (the input grads sent by hoisted adapters)

Notes: c4 aliases dW with the boundary grad; still ok on CPU and GPU

<a id="a554"></a>**A554** · held · code_reading · target `nnscaler/runtime/_patch_torch_pipelining_backend.py:stage_backward_input` (`stage_backward_input`)

> In fixall, an object detached in place is never needed with its graph later: detach_ runs only when param_groups is empty, and a Parameter output always creates a direct param group

Notes: fixall lacks the 't.grad_fn is not None' guard from the writeup's fix.patch, but a leaf Parameter output always reaches the direct group (acc_p is in model.parameters()), so the guard is redundant

## nnscaler/runtime/adapter/collectives.py

<a id="a17"></a>**A17** · held · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:all_gather/reduce_scatter/all_to_all` (`all_gather`, `reduce_scatter`, `all_to_all`)

> Collectives concatenate / scatter in the order of the ranks list, not the backend group order.

Notes: Permuted placements on 3 and 4 devices matched the reference.

<a id="a47"></a>**A47** · violated · disposable_script · target `nnscaler/runtime/adapter/collectives.py:rvgather` (`rvgather`)

> A reduce-based adapter leaves its input tensor unchanged on non-destination ranks.

Notes: Shown for gloo dist.reduce only (probe_gloo_reduce.py, 4 ranks). rvgather does not clone itensor on non-dst ranks. No nnScaler-level impact shown yet.

<a id="a59"></a>**A59** · violated · disposable_script · target `nnscaler/runtime/adapter/collectives.py` (not placed in the code)

> Every collective is out-of-place (module docstring): inputs are not modified

Notes: rvgather on non-dst gloo ranks mutates its input; all_reduce clones, others allocate

<a id="a107"></a>**A107** · violated · code_reading · target `nnscaler/runtime/adapter/collectives.py:rvgather` (`rvgather`)

> An adapter must not modify its input tensor on any rank.

Notes: Non-dst ranks pass itensor straight to dist.reduce, which gloo overwrites with partial sums (all_reduce clones first). It cannot be observed e2e because the only emitted use (a forward V-narrowed stage output) is never read again.

<a id="a127"></a>**A127** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:chunk` (`chunk`)

> An in-place write through a partitioned op on a replicated attribute reaches every replica of the attribute

Notes: chunk returns a view of the local replica only; each rank updates only its own slice (c3/c4/c7/c8)

<a id="a366"></a>**A366** · held · code_reading · target `nnscaler/runtime/adapter/collectives.py:chunk` (`chunk`)

> chunk returns a view of its input (an in-place write on it reaches the source)

Notes: itensor.chunk(...)[idx].detach(), a view; this is why the split write is half-applied rather than lost

<a id="a367"></a>**A367** · held · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> A tensor received by move is a new buffer, so writes to it never reach the sender's parameter

Notes: pp_clamp_tail: clamp_ on stage 1 is lost

<a id="a375"></a>**A375** · inconclusive · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> An async move send buffer is not mutated before the send completes.

Notes: Gencode isends the live param alias (multiref clone_level 0). CPU/gloo shows no divergence; GPU/NCCL not tested.

<a id="a384"></a>**A384** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> A tensor whose dim varies at runtime gets None in the move shape

Notes: follows from the wrong constness above

<a id="a409"></a>**A409** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> The static shape passed to move() equals the runtime shape of the sent tensor

Notes: (1,4,8) static vs (4,4,8)/(2,4,8) runtime after rule-2 constness

<a id="a410"></a>**A410** · violated · disposable_script · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> A send/recv size mismatch on the NCCL backend raises an error

Notes: NCCL 2.27 delivers the prefix silently for small messages; it hangs for 256KiB vs 32KiB; gloo raises an enforce error

<a id="a411"></a>**A411** · held · disposable_script · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> After a truncated NCCL p2p transfer, later transfers on the same pair stay aligned

Notes: T2/T6 after a mismatch received the correct data

<a id="a479"></a>**A479** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> A tensor passed to an async isend is not written until its work completes.

Notes: the sent tensor is the module buffer itself (multiref clone_level 0); the next microbatch's forward writes it before drain_sends

<a id="a482"></a>**A482** · held · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move (sync)` (`move`)

> Synchronous send completes before the next segment writes the sent storage.

Notes: sync controls OK on CPU and GPU

<a id="a492"></a>**A492** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> The moved value on dst equals what the consumer would read in eager at consumption time

Notes: move snapshots the value at send time into a fresh torch.empty buffer, so aliasing with the destination rank's dataloader dict or with another received tensor is lost

<a id="a497"></a>**A497** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:all_gather` (`all_gather`)

> The local input of an async all_gather is not modified between issue and wait

Notes: c7: the next stage-0 forward updates the buffer shard in place before the stage-1 wait; gloo also writes the gathered result back into tensor_list[local], which is the live buffer

<a id="a573"></a>**A573** · violated · direct_e2e · target `nnscaler/runtime/adapter/collectives.py:move` (`move`)

> A recv with a too-large static buffer fails loudly

Notes: gloo accepts a shorter message into a larger torch.empty buffer, so the stale shape is silent in the forward pass

<a id="a578"></a>**A578** · held · code_reading · target `nnscaler/runtime/adapter/collectives.py:rdgather` (`rdgather`)

> All rdgather source shards have identical runtime shapes (shape synced from srcs[0] only)

Notes: Uniform chunk partitions plus divisibility checks on dynamic dims (known issue 09/24) guarantee it

## nnscaler/runtime/adapter/nn.py

<a id="a60"></a>**A60** · held · disposable_script · target `nnscaler/runtime/adapter/nn.py` (not placed in the code)

> backward of each fused comm Function is the adjoint of forward for any dim/rank order/dsts

Notes: 4 ranks, 3 rank orders, 5 dims, alltoall with reversed dsts

<a id="a81"></a>**A81** · violated · direct_e2e · target `nnscaler/runtime/adapter/nn.py:split_allgather` (`split_allgather`)

> Adapter outputs do not alias tensors that other consumers hold

Notes: The forward chunk is a view of the local tensor; a partitioned in-place op writes through it into a tensor that a fullslice view also references

<a id="a117"></a>**A117** · held · code_reading · target `nnscaler/runtime/adapter/nn.py` (not placed in the code)

> Differentiable adapter autograd Functions save no tensors with save_for_backward, so a checkpoint region that holds only adapters is never replayed.

Notes: Only ctx attributes (ranks, dim) are stored. The rank-0 gencode of c1 shows a checkpoint that holds only allgather_split.

## nnscaler/runtime/adapter/reducer.py

<a id="a4"></a>**A4** · held · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Bucket.sync_grads` (`sync_grads`)

> After zero_use_reduce_scatter, only the local chunk of _contiguous_grads is reduced, but param.grad of every bucket param is set to a view of the whole buffer (non-local chunks hold partial grads); the optimizer and gnorm read only _param_for_optimizer.grad, so values stay correct

Notes: rs_async / lc_rs6 OK; any user code that reads model param.grad under ZeRO-1 rs would see partial gradients (not compared by the oracle)

<a id="a5"></a>**A5** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer.build_buckets` (`build_buckets`)

> Each bucket buffer length is divisible by the zero subgroup size, so the opt chunks tile it exactly (param-level: max_group_size*zero_size; element-level: padded to align*len(ranks))

Notes: len(ranks) is a multiple of zero_size since num_scale_units % zero_ngroups == 0

<a id="a7"></a>**A7** · inconclusive · code_reading · target `nnscaler/runtime/adapter/reducer.py:Bucket.register_hooks (z3)` (`register_hooks`)

> ZeRO-3 hook-time reduce_scatter needs every rank of the zero subgroup to fire AccumulateGrad hooks for the same params in the same order (synchronous collectives in backward hooks)

Notes: holds for SPMD plans; not checked for reducers that span pipeline stages or asymmetric custom policies

<a id="a29"></a>**A29** · held · disposable_script · target `nnscaler/runtime/adapter/reducer.py:FlattenParamInfo.get_embeded_params` (`get_embeded_params`)

> With ZeRO-1 param-level sharding every parameter lies wholly inside one rank's optimizer chunk, and the embedded params alias the contiguous param/grad buffers so Muon's in-place update is all-gathered

Notes: muon1.py/hyb1.py exact match vs torch.optim.Muon, 4 ranks, incl. padding-only rank

<a id="a38"></a>**A38** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer` (`Reducer`)

> A parameter is in _z3_gathered_params iff its .data holds the full gathered tensor

Notes: Only prefetch_param adds to the set and only postevict_param rebinds to the shard (and discards)

<a id="a73"></a>**A73** · held · disposable_script · target `nnscaler/runtime/adapter/reducer.py:Reducer.__init__` (`__init__`)

> zero subgroups of the npp sync group exist in DeviceGroup when build_optimizer's compute_config has zero_ngroups>1 but the ParallelModule was compiled without ZeRO

Notes: m_pm0_opt1g2 on 8 ranks built and trained correctly

<a id="a83"></a>**A83** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.prefetch_param` (`prefetch_param`)

> All ranks of a ZeRO-3 zero subgroup reach prefetch_param of the same param at matching points of their schedule

Notes: false when the reducer spans pipeline stages

<a id="a88"></a>**A88** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.postevict_param` (`postevict_param`)

> Parameters are only modified by the optimizer, so the all-gathered ZeRO-3 copy can be dropped without writing back

Notes: in-forward weight clipping is lost under ZeRO-3

<a id="a125"></a>**A125** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer.build_buckets` (`build_buckets`)

> Bucket layout follows the add_param order (a stable sort only by param class), so it is identical across ranks only if the add_param order is identical.

Notes: no global canonical re-sorting happens in the runtime

<a id="a158"></a>**A158** · held · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Bucket.post_grad_hook` (`post_grad_hook`)

> With the same param order, async buckets complete in the same order on all ranks even when num_segments differs per rank

Notes: c1-c4 OK

<a id="a175"></a>**A175** · held · disposable_script · target `nnscaler/runtime/adapter/reducer.py:Bucket.sync_grads` (`sync_grads`)

> With async reducers the per-group order of collectives (hook all_reduce/reduce_scatter, then the presence all_reduce) is identical on all ranks of a reducer group, including when an encoder is inactive on some plan ranks

Notes: no hang or mismatch in 9 async configurations

<a id="a199"></a>**A199** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.prefetch_param` (`prefetch_param`)

> All ranks of a ZeRO-3 zero subgroup call prefetch_param (all_gather_into_tensor) for the same parameter in the same order and the same number of times.

Notes: Violated by non-staged graph.assign plans: s1 (silent splice), h1 (hang).

<a id="a216"></a>**A216** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.postevict_param` (`postevict_param`)

> Under ZeRO-3, changes made to the gathered full parameter between prefetch_param and postevict_param are kept (written back to the shard).

Notes: postevict sets param.data = _contiguous_params[start:end] and does no write-back; the clamp is lost.

<a id="a233"></a>**A233** · inconclusive · code_reading · target `nnscaler/runtime/adapter/reducer.py:post_grad_hook (zero3)` (`post_grad_hook`)

> The reduce_scatter_tensor issued inside AccumulateGrad hooks runs in the same param order on every rank of the zero subgroup

Notes: Holds for symmetric dp/tp code; a rank-asymmetric custom policy with replicated params could break it (see follow-up)

<a id="a322"></a>**A322** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Bucket.sync_grads` (`sync_grads`)

> Under ZeRO-3 every bucket param is evicted (1-D shard) before sync_grads

Notes: A param without a grad in this iteration stays gathered after backward_prefetch_param

<a id="a323"></a>**A323** · held · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Bucket.sync_grads` (`sync_grads`)

> With use_none_grad, a bucket used on any reducer rank is reduced on all ranks (MAX presence), and an all-unused bucket leaves the opt param grad None

Notes: c0 and c3 OK

<a id="a332"></a>**A332** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer._bind_params` (`_bind_params`)

> When wake_up runs, every ZeRO-3 param holds its 1-D shard (numel == chunk)

Notes: c1_sleep: w2 is (4,4) because backward gathered it and it got no grad

<a id="a345"></a>**A345** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:postevict_param` (`postevict_param`)

> Writes to a gathered ZeRO-3 parameter between prefetch and evict persist to the shard

Notes: param.data is reset to _contiguous_params[start:end] without copy-back (c2b)

<a id="a349"></a>**A349** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:postevict_param` (`postevict_param`)

> Gathered ZeRO-3 params are read-only between prefetch and postevict (no write-back is needed)

Notes: an in-place .data.masked_fill_ in forward is discarded (h2_data_prune)

<a id="a350"></a>**A350** · violated · code_reading · target `nnscaler/runtime/adapter/reducer.py:prefetch_param` (`prefetch_param`)

> param.shape == info.shape means the param is already gathered

Notes: fails for shape (1,), which is known scw #13; not re-reported

<a id="a353"></a>**A353** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.postevict_param` (`postevict_param`)

> A parameter's value after forward equals its value as modified in forward (in-place writes persist).

Notes: ZeRO-3 drops in-place writes to the gathered copy (c3_data_clamp_z3).

<a id="a355"></a>**A355** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer.prefetch_param` (`prefetch_param`)

> An evicted ZeRO-3 param never has its full shape (else the gather is skipped): shard shape is (ceil(n/zgroup),), which equals the full shape only for n==1 or zgroup==1

Notes: the n==1 and zgroup==1 cases are known (scw #13, our #02)

<a id="a357"></a>**A357** · violated · code_reading · target `nnscaler/runtime/adapter/reducer.py:Bucket.sync_grads/_apply_pre_hooks` (`sync_grads`, `_apply_pre_hooks`)

> Reducer pre-hooks see the grads before any synchronization

Notes: Under ZeRO-3, post_grad_hook already reduce-scatters each grad in the AccumulateGrad hook, so pre-hooks see the subgroup-reduced shard. That is harmless for the documented linear div_/mul_ hooks; not tested (needs a custom training loop).

<a id="a362"></a>**A362** · violated · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.postevict_param` (`postevict_param`)

> Writes made to the gathered full parameter in forward are carried back to the local shard before eviction

Notes: tp_z3 and pp_z3 mismatch; the use_zero 0/1 controls pass

<a id="a377"></a>**A377** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:FlattenParamInfo.flatten/unflatten` (`flatten`, `unflatten`)

> flatten / unflatten place every embedded param at its bucket_param_buffer_start offset, consistent with the param reordering done by param-level sharding

Notes: Both iterate params_info and slice by offsets

<a id="a379"></a>**A379** · held · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer.build_buckets` (`build_buckets`)

> Under use_zero=3 every trainable param is split element-wise in step 0 even with zero_param_level_sharding=True, so param-level sharding only changes the local buffer layout

Notes: lines 1208-1230 (main) run before the param-level branch; param_sizes use chunk numel

<a id="a380"></a>**A380** · violated · code_reading · target `nnscaler/runtime/adapter/reducer.py:Reducer.prefetch_param (main)` (`prefetch_param`)

> param.shape == info.shape iff the param is gathered, except for numel==1 params or zero_size==1

Notes: only for the known cases (scw bug 13, known 02); fixed by _z3_gathered_params in scw/fixall

<a id="a382"></a>**A382** · held · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Bucket (z3 param-level)` (`Bucket`)

> Buffer regions that hold no chunk on a rank stay zero and get zero grads, so AdamW (with wd) leaves them at 0 and they do not affect gnorm

Notes: c1-c17 state/opt/gnorm checks pass on fixall

<a id="a433"></a>**A433** · held · disposable_script · target `nnscaler/runtime/adapter/reducer.py:Reducer.build_buckets` (`build_buckets`)

> Parameters with different resolved ParamBucketConfig never share a bucket (also with zero_param_level_sharding tail-bucket merging)

Notes: buckets printed [(2,2),(1,2)] for post vs slow in zero 0/1/3

<a id="a590"></a>**A590** · held · direct_e2e · target `nnscaler/runtime/adapter/reducer.py:Reducer.build_buckets` (`build_buckets`)

> Under ZeRO-3 a rank's z3 shard of a param is [z3_rank*chunk, min((z3_rank+1)*chunk, numel)), and pend-pstart equals the padded chunk, so the i-th sub_rank holds slice i.

Notes: The padding case with zero_ngroups=2 at nproc 8 passes on scw / fixall

## nnscaler/runtime/checkpoint.py

<a id="a22"></a>**A22** · violated · direct_e2e · target `nnscaler/runtime/checkpoint.py:_optimizer_sources` (`_optimizer_sources`)

> Every trained parameter in a ZeRO bucket gets at least one optimizer source, so its state reaches the target

Notes: zero-numel param: pstart == pend, so no ZeRO-1 source; ZeRO-3 breaks at lo >= total = 0

<a id="a23"></a>**A23** · violated · direct_e2e · target `nnscaler/runtime/checkpoint.py:_read_model_region` (`_read_model_region`)

> Every original tensor in the checkpoint has at least one non-skipped shard

Notes: scw/fixall skip ZeRO-3 shards with end <= start, which covers every shard of a zero-numel param

<a id="a24"></a>**A24** · held · direct_e2e · target `nnscaler/runtime/checkpoint.py:_gather_region` (`_gather_region`)

> Flat ZeRO-3 target chunks are assembled correctly from TP boxes partitioned differently

Notes: c1/c2/c6 match the reference on scw/fixall

<a id="a178"></a>**A178** · violated · direct_e2e · target `nnscaler/runtime/checkpoint.py:_ModuleStateReader._optimizer_sources` (`_optimizer_sources`)

> The opt_idx of a bucket in extra_states[rank] names the same bucket in optimizer_states[r] for every r in opt_idx2ranks[opt_idx]

Notes: a1/a2 NEW_NUMERIC

<a id="a180"></a>**A180** · held · code_reading · target `nnscaler/runtime/checkpoint.py:align_extra_states` (`align_extra_states`)

> Sharded / dedup loads reject any change of the ZeRO layout

Notes: compares zero, model_idx2opt_idx, opt_idx2ranks and the compute_config fields

<a id="a368"></a>**A368** · held · disposable_script · target `nnscaler/runtime/checkpoint.py:load_from_rank_state_dicts` (`load_from_rank_state_dicts`)

> For a mixed module, the target model and optimizer state after load_from_rank_state_dicts equals the state after merge_state_dicts + load_merged_state_dict, for every ZeRO 0/1 source/target pair and both per-rank and deduped checkpoints.

Notes: 6 plan pairs x 7 variants; a negative control (optimizer not loaded) is detected

<a id="a565"></a>**A565** · inconclusive · code_reading · target `nnscaler/runtime/checkpoint.py:_gather_region` (`_gather_region`)

> Overlapping shards of one tensor agree. Later shards overwrite earlier ones without a check (merge_model_state_dicts checks only shards with identical slicers).

Notes: Not reachable with stale files because the IndexError above comes first.

<a id="a589"></a>**A589** · violated · direct_e2e · target `nnscaler/runtime/checkpoint.py:_ModuleStateReader._optimizer_sources` (`_optimizer_sources`)

> For a bucketed parameter, model_idx2opt_idx gives the same opt_idx on every rank of opt_idx2ranks[opt_idx][0].

Notes: Rank 1 numbers its reducers [0,1] then [1,2], rank 2 numbers [1,2] then [2,3], so the [1,2] bucket is opt_idx 1 on rank 1 and 0 on rank 2

<a id="a601"></a>**A601** · violated · disposable_script · target `nnscaler/runtime/checkpoint.py:load_from_rank_state_dicts` (`load_from_rank_state_dicts`)

> States constructed for a target ParallelModule are only placed in [loc.offset, loc.offset + loc.count).

Notes: count=0 for a PM frozen as a whole, but _construct_optim_state(child) still returns indices 0..n-1 (named_parameters positions), which are written at loc.offset+index.

<a id="a602"></a>**A602** · violated · disposable_script · target `nnscaler/runtime/checkpoint.py:load_from_rank_state_dicts` (`load_from_rank_state_dicts`)

> Non-parallel optimizer states are matched to target parameters by identity (name), as the ZeRO-1 NonParallelModule branch does.

Notes: Non-ZeRO branch: zip(non_parallel_names, source_indices) with only a length check.

<a id="a603"></a>**A603** · violated · disposable_script · target `nnscaler/runtime/checkpoint.py:_check_optimizer_layout` (`_check_optimizer_layout`)

> A per-rank optimizer state dict whose trainable-parameter set differs from the target optimizer's is rejected.

Notes: Detected for PM freeze swaps (parallel_module_locs) and npp ZeRO-1 (non_parallel_param_locs). Not detected for npp ZeRO-0 swaps with equal counts, but positional per-rank loading is torch semantics.

## nnscaler/runtime/cpu_offloading.py

<a id="a56"></a>**A56** · held · code_reading · target `nnscaler/runtime/cpu_offloading.py:CPUOffloadContext._pack` (`_pack`)

> Offload is active only for CUDA tensors (CPU mode is a no-op)

Notes: _pack returns non-cuda tensors unchanged, so CPU oracle runs cannot exercise offload

<a id="a57"></a>**A57** · held · direct_e2e · target `nnscaler/runtime/cpu_offloading.py:_OffloadedStorage` (`_OffloadedStorage`)

> A storage saved through several views gets one snapshot, and the views unpack with the original shape, stride and offset

Notes: GPU offload_gpu case OK

<a id="a329"></a>**A329** · held · direct_e2e · target `nnscaler/runtime/cpu_offloading.py:_OffloadedStorage.unpack` (`unpack`)

> Unpacking an _OffloadedTensor twice (I then W) returns the same snapshot data.

Notes: device_tensor is cached after the first prefetch. c1/c2/c3 GPU OK.

<a id="a330"></a>**A330** · held · code_reading · target `nnscaler/runtime/cpu_offloading.py:_OffloadBatch.prefetch_tensors` (`prefetch_tensors`)

> prefetch_tensors only looks up handles in the unpacking context's own batch, so F(m+1) appending to a new batch cannot affect what W(m) unpacks.

Notes: self.batch is per context; only last_batch (a weakref) is global.

<a id="a406"></a>**A406** · held · direct_e2e · target `nnscaler/runtime/cpu_offloading.py:_VersionCounter` (`_VersionCounter`)

> release_storage's .data swap does not change the shared version counter, so the offload version check does not fire on released outputs

Notes: no RuntimeError on GPU in c1/c2

## nnscaler/runtime/device.py

<a id="a456"></a>**A456** · violated · disposable_script · target `nnscaler/runtime/device.py:_DeviceGroup.get_group` (`get_group`)

> Every uncached group passed to get_group is requested by all world ranks in the same order (torch.distributed.new_group contract).

Notes: trimmed_broadcast_merged_state_dict calls get_group(dst_ranks) only on dst ranks (non-dst ranks are rejected with ValueError). A per-unit restore creates groups '1100' on ranks 0,1 and '0011' on ranks 2,3 with the same torch group name.

## nnscaler/runtime/dtensor.py

<a id="a389"></a>**A389** · violated · disposable_script · target `nnscaler/runtime/dtensor.py:DTensor._get_tp_groups` (`_get_tp_groups`)

> The ranks that hold slices of a partitioned attribute, in rank order, form consecutive full covers [0:a],[a:b],...,[..:N], one cover per TP group.

Notes: Fails when a slice is replicated on consecutive devices (0,1 -> half0; 2,3 -> half1)

<a id="a390"></a>**A390** · inconclusive · code_reading · target `nnscaler/runtime/dtensor.py:DTensor._get_pp_groups` (`_get_pp_groups`)

> Holders of an attribute are runs of consecutive ranks of equal length, and each PP group has exactly one holder.

Notes: The code comment itself says other placements may need explicit metadata. A replicated param on devices {0,1,3} of a unit would trip 'same number of ranks'. Not run.

<a id="a398"></a>**A398** · violated · disposable_script · target `nnscaler/runtime/dtensor.py:DTensor._get_pp_groups` (`_get_pp_groups`)

> Holders of a tensor form equal-length runs of consecutive ranks (no run crosses a scale-unit boundary)

Notes: replicated on {0,1,3}, or on {0,3} with nproc 8 -> AssertionError

<a id="a399"></a>**A399** · violated · disposable_script · target `nnscaler/runtime/dtensor.py:DTensor._get_tp_groups` (`_get_tp_groups`)

> All holders of an orig_name have the same partitioned dim / layout as the first holder

Notes: buffers / frozen params: full on one device, split on others (gen.py checks only params with grads)

<a id="a401"></a>**A401** · held · code_reading · target `nnscaler/runtime/dtensor.py:DTensor._gather_pp` (`_gather_pp`)

> When every holder has the same layout, each PP group has exactly one holder, which holds the full tensor after the TP gather, or an assert fires

Notes: case analysis over periodic holder sets; B8/C4 controls are correct

<a id="a458"></a>**A458** · held · code_reading · target `nnscaler/runtime/dtensor.py:DTensor._create_pgs` (`_create_pgs`)

> get_groups in DTensor runs with identical memberships on every rank.

Notes: Groups come from attr_metas, which are replicated on every rank.

<a id="a537"></a>**A537** · held · code_reading · target `runtime/dtensor.py:DTensor._get_pp_groups` (`_get_pp_groups`)

> Consecutive-holder grouping yields exactly one holder per pp group when holders are a per-scale-unit prefix

Notes: holders [0,1,3,4] of 6 -> [[0,2],[1],[3,5],[4]]

## nnscaler/runtime/executor.py

<a id="a21"></a>**A21** · held · code_reading · target `nnscaler/runtime/executor.py:Executor._apply_backward_pre_hook` (`_apply_backward_pre_hook`)

> The loss is the first output with a None gradient among the deduplicated segment outputs

Notes: parallel.py requires graph output 0 to be the loss; no counterexample constructed

<a id="a39"></a>**A39** · held · direct_e2e · target `nnscaler/runtime/executor.py:fexecute` (`fexecute`)

> The k-th fexecute call of a segment in one train_step is microbatch k

Notes: Holds for 1f1b, 1f1b_interleaved and gpipe by construction; checked e2e with interleaved

<a id="a46"></a>**A46** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.release_storage` (`release_storage`)

> Releasing a stage output's storage after the send never destroys data that the deferred W pass needs, including outputs saved by their own grad_fn (exp/sigmoid) and parameter leaves passed as stage outputs.

Notes: Parameter outputs have grad_fn None and are skipped. Saved outputs keep their storage through SavedVariable tensor_data. c1/c5 OK.

<a id="a136"></a>**A136** · held · code_reading · target `nnscaler/runtime/executor.py:Executor.backward_input` (`backward_input`)

> A stage whose inputs do not require grad (stage 0) defers the whole backward to backward_weight, so its recompute regions replay only in W.

Notes: if not input_tensors: _WeightBackwardState(output_tensors=...) then torch.autograd.backward in W.

<a id="a163"></a>**A163** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.release_storage` (`release_storage`)

> A view output is released together with its base only when the base has no holder besides its own Python object and this view; a base shared with another output or view is never swapped

Notes: c1/c3 gencode shows release_storage on views with shared bases; results match PyTorch

<a id="a164"></a>**A164** · held · code_reading · target `nnscaler/runtime/executor.py:Executor.backward` (`backward`)

> Dedup by (id(output), id(grad)) keeps distinct gradients of a duplicated (multiref) output and drops only true duplicates

Notes: Same-object grads only arise when the same consumer dtensor returns one grad twice, which is the full sum

<a id="a302"></a>**A302** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.fexecute` (`fexecute`)

> A consumer stage never shares a TensorImpl with the producer stage's output, so producer-side detach_ / .data swap cannot reach the consumer's saved tensors

Notes: Checked on pp2 (adapter recv) and pp_size 1 (detach alias) layouts

<a id="a331"></a>**A331** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.release_storage` (`release_storage`)

> A stage output saved inside an offload group can be released, because the offload pack hook keeps no reference to it, and backward then uses the CPU snapshot.

Notes: In c2 and c3 the stage-0 output comes from an offload group (tanh/mul save it). Results match.

<a id="a405"></a>**A405** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.release_storage` (`release_storage`)

> A stage output saved for backward only through the CPU-offload pack hook may be released because the backward reads the pinned CPU snapshot, not the impl

Notes: GPU oracle OK for tanh result, transpose-view+base and mul outputs

<a id="a431"></a>**A431** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.release_storage` (`release_storage`)

> release_storage never frees the buffer of an in-flight async send

Notes: hold_send keeps a detach() alias (separate impl, so it does not count toward _use_count). GPU 3x ok

<a id="a444"></a>**A444** · held · disposable_script · target `nnscaler/runtime/executor.py:_run_input_grad_callbacks` (`_run_input_grad_callbacks`)

> A registered tensor consumed by several segments on one rank fires once, after the last consumer's backward, with the sum of the gradients

Notes: interleaved/zero_bubble with colocated stage 0 and stage 2 consumers

<a id="a445"></a>**A445** · held · disposable_script · target `nnscaler/runtime/executor.py:backward_input` (`backward_input`)

> Under use_fbw the callback gets the full input gradient at B time

Notes: 1f1b+fbw, zero_bubble

<a id="a447"></a>**A447** · violated · disposable_script · target `nnscaler/runtime/executor.py:_run_input_grad_callbacks` (`_run_input_grad_callbacks`)

> An input with no differentiable path delivers None to the callback

Notes: raises on fixall; main fails earlier (known 22)

<a id="a532"></a>**A532** · violated · disposable_script · target `nnscaler/runtime/executor.py:fexecute dummy handling` (`fexecute`)

> A dummy microbatch does not influence real microbatches

Notes: through the SyncBN all-gather across scale units

<a id="a540"></a>**A540** · violated · disposable_script · target `nnscaler/runtime/executor.py:Executor.fexecute (scw)` (`fexecute`)

> Under SyncBN, the scale-unit replicas of BatchNorm2d buffers stay identical after a train step

Notes: Held on main and on scw without per-rank dummies; violated on scw/fixall with per-rank dummies (buffer clone only on the dummy rank).

<a id="a555"></a>**A555** · held · direct_e2e · target `nnscaler/runtime/executor.py:Executor.fexecute` (`fexecute`)

> A stage output consumed by a colocated segment is aliased via detach().requires_grad_() before that segment's forward, so in-place detach_ of the original after B does not affect it

Notes: c1/c3 OK. All forwards of a microbatch come before its first B in zero_bubble/interleaved

<a id="a556"></a>**A556** · held · code_reading · target `nnscaler/runtime/executor.py:Executor.backward_input` (`backward_input`)

> Same-object outputs with distinct grads are kept (summed by autograd), and same-object outputs with the same grad object are deduped (the grad already sums all uses)

Notes: Consistent with fexecute's id-keyed alias map

## nnscaler/runtime/function/function.py

<a id="a11"></a>**A11** · violated · direct_e2e · target `nnscaler/runtime/function/function.py:embedding` (`embedding`)

> padding_idx semantics match torch.nn.functional.embedding for every legal padding_idx.

Notes: Negative padding_idx is dropped.

<a id="a36"></a>**A36** · held · direct_e2e · target `nnscaler/runtime/function/function.py:multiref` (`multiref`)

> multiref with clone_level 0 returns the same tensor object for every alias, so aliasing survives when no adapter sits between

Notes: c4: both replicated consumers share one gathered buffer

<a id="a93"></a>**A93** · held · direct_e2e · target `nnscaler/runtime/function/function.py:multiref` (`multiref`)

> multiref with clone_level=0 returns aliases, so an in-place update by one consumer is visible to the alias sent after the segment

Notes: ema_pp_builtin OK

<a id="a114"></a>**A114** · violated · direct_e2e · target `nnscaler/runtime/function/function.py:checkpoint` (`checkpoint`)

> Side effects of a recompute group (in-place buffer writes) run once per forward pass.

Notes: Only hooks are skipped in replay (in_recompute_replay); EMA/BatchNorm buffer updates re-run.

<a id="a135"></a>**A135** · held · direct_e2e · target `nnscaler/runtime/function/function.py:checkpoint` (`checkpoint`)

> Under split backward each autograd graph task (B, and each W autograd.grad call) that unpacks a region's saved tensor replays the whole region including its collectives; ranks of a TP group replay at the same schedule points.

Notes: Held for SPMD fn plans (c1-c3); main runs one W call per param group (more replays), fixall one.

<a id="a142"></a>**A142** · held · disposable_script · target `nnscaler/runtime/function/function.py:select_scatter` (`select_scatter`)

> The masked_scatter emulation equals torch.select_scatter for negative index and dim > 0

Notes: bitwise equal

<a id="a244"></a>**A244** · held · direct_e2e · target `nnscaler/runtime/function/function.py:setitem` (`setitem`)

> x[idx] = v keeps SSA semantics under partitioning

Notes: c_setitem_data OK

<a id="a249"></a>**A249** · held · direct_e2e · target `nnscaler/runtime/function/function.py:multiref` (`multiref`)

> multiref aliases (clone_level 0) are the same tensor object, so in-place writes through one alias are seen by the others on the same device

Notes: tied-start cases OK

<a id="a312"></a>**A312** · violated · disposable_script · target `nnscaler/runtime/function/function.py:checkpoint` (`checkpoint`)

> A recompute region is replayed at most once per microbatch backward (B and W share the recomputed activations).

Notes: zero_bubble: 3 runs (forward, I in graph task A, W in graph task B); 1f1b: 2 runs.

<a id="a314"></a>**A314** · held · disposable_script · target `nnscaler/runtime/function/function.py:call_hook` (`call_hook`)

> OpPlan hooks inside a recompute region run exactly once per forward, also under zero_bubble's W-time replay.

Notes: calls > 1 covers the third run.

<a id="a363"></a>**A363** · violated · direct_e2e · target `nnscaler/runtime/function/function.py:checkpoint` (`checkpoint`)

> The backward replay of a recompute region sees the same parameter values as the original forward

Notes: rc_after_z0: a .data.clamp_ after the region changes the replayed activations

<a id="a493"></a>**A493** · held · code_reading · target `nnscaler/runtime/function/function.py:multiref` (`multiref`)

> multiref with clone_level 0 (the default outside ZeRO-3 params) returns the same object, so single-rank aliasing is preserved

Notes: c2_ctrl_dp OK. clone_level=1 is only set for ZeRO-3 multiref of params (codegen/module/module.py:1119)

<a id="a525"></a>**A525** · violated · direct_e2e · target `nnscaler/runtime/function/function.py:checkpoint` (`checkpoint`)

> Only hooks (call_hook) are suppressed during replay; model ops with side effects (in-place buffer or param writes) inside the group run again in backward.

Notes: c6 generated code and oracle (known root cause 99ede87).

<a id="a587"></a>**A587** · violated · direct_e2e · target `nnscaler/runtime/function/function.py:embedding` (`embedding`)

> Index-valued keywords are normalized like PyTorch does (negative padding_idx -> num_embeddings + padding_idx).

Notes: padding_idx=-1 becomes None

## nnscaler/runtime/gnorm.py

<a id="a6"></a>**A6** · held · direct_e2e · target `nnscaler/runtime/gnorm.py:prepare_for_grad_clip` (`prepare_for_grad_clip`)

> Under ZeRO, a reducer whose subgroup has 1 rank (zero disabled) still uses nreplicated*zero_ngroups, which equals its number of full-grad copies

Notes: z1_ng2_n6, repl_z1_ng2 gnorm OK

<a id="a49"></a>**A49** · held · direct_e2e · target `nnscaler/runtime/gnorm.py:_calc_grad_replicas` (`_calc_grad_replicas`)

> For one tid, nreplicas (nranks without ZeRO, nreplicated*zero_ngroups with ZeRO) equals the number of full copies of that grad summed over the world.

Notes: c7: a replicated partition with ZeRO-1 over 8 ranks gives a gnorm that matches PyTorch.

<a id="a50"></a>**A50** · violated · direct_e2e · target `nnscaler/runtime/gnorm.py:calcuate_gnorm` (`calcuate_gnorm`)

> The gnorm is computable for any floating parameter dtype that the model trains in.

Notes: float64 raises in torch.norm(dtype=float32) (c5).

<a id="a148"></a>**A148** · held · disposable_script · target `nnscaler/runtime/gnorm.py:clip_gnorm` (`clip_gnorm`)

> global gnorm equals the single-device grad norm when some ranks hold no params of a module

Notes: float32 lane; float64 grads are rejected by torch.norm(dtype=float32) in calcuate_gnorm (documented-lane limitation, not reported)

<a id="a361"></a>**A361** · held · code_reading · target `nnscaler/runtime/gnorm.py:prepare_for_grad_clip` (`prepare_for_grad_clip`)

> Non-reducer params are counted with nreplicas equal to their number of replicas.

Notes: _calc_grad_replicas over ranksset {(r,)}.

## nnscaler/runtime/hybrid_optimizer.py

<a id="a376"></a>**A376** · held · direct_e2e · target `nnscaler/runtime/hybrid_optimizer.py:HybridOptimizer.__init__` (`__init__`)

> For every sub-optimizer, the param indices in sub.state_dict()['param_groups'] (Muon renumbered with list(range(len(flat_map)))) match param_loc order, including empty and padding-only Muon groups

Notes: Merged optimizer state matches the reference for both pipeline layouts

## nnscaler/runtime/initialization.py

<a id="a63"></a>**A63** · held · disposable_script · target `nnscaler/runtime/initialization.py:capture_init_weights` (`capture_init_weights`)

> Shard replay of a deterministic constructor equals eager construction.

Notes: views, tied weights, in-place writes after the view was taken, meta trace

<a id="a450"></a>**A450** · held · disposable_script · target `nnscaler/runtime/initialization.py:DeferredInitialization._seed` (`_seed`)

> per-op seeds depend only on initial seed and dispatch index, so the stream does not depend on which tensors a rank replays

Notes: p1/p2 discarded draws and generator draws, all plans agree

<a id="a451"></a>**A451** · held · disposable_script · target `nnscaler/runtime/initialization.py:capture_init_weights` (`capture_init_weights`)

> tied weights / same source object share one materialization and replicas are bitwise equal

Notes: tied l2/head across pp stages

<a id="a463"></a>**A463** · violated · disposable_script · target `nnscaler/runtime/initialization.py:DeferredInitialization._seed` (`_seed`)

> The ATen dispatch sequence of a constructor is the same in the compile-time capture (grad on) and the runtime capture (no_grad), so _calls-based seeds match.

Notes: matmul folding depends on requires_grad of the 2D operand.

<a id="a471"></a>**A471** · violated · disposable_script · target `nnscaler/runtime/initialization.py:DeferredInitialization._seed` (`_seed`)

> The compile capture and the runtime capture dispatch the same op sequence for the same constructor, so per-op seeds (initial_seed + _calls*K) agree.

Notes: Grad mode adds aten.detach (saved outputs) and an extra op for in-place original_self in the compile capture only.

<a id="a472"></a>**A472** · held · disposable_script · target `nnscaler/runtime/initialization.py:DeferredInitialization._op` (`_op`)

> Backend-selecting composites (sdpa, conv, batch_norm, max_pool1d, cdist) decompose the same way with grad on/off on meta tensors.

Notes: Meta tensors are not CPU/CUDA so grad-dependent fast paths are never taken; only matmul folding (known) changes the decomposition; extra counts come from autograd saves.

## nnscaler/runtime/module.py

<a id="a19"></a>**A19** · held · direct_e2e · target `nnscaler/runtime/module.py:ParallelModule._scale_loss` (`_scale_loss`)

> On every device holding the loss, the loss backward pre-hook fires once per microbatch in microbatch order, so is_dummy_batch[accum_idx] masks the right microbatch

Notes: 1f1b, zero_bubble, 1f1b_interleaved and non-pipeline all matched the reference with dummy masks

<a id="a20"></a>**A20** · violated · disposable_script · target `nnscaler/runtime/module.py:CubeModule.zero_grad` (`zero_grad`)

> At the start of train_step, every trainable parameter's gradient is cleared, not only reducer-managed ones

Notes: parameters without a reducer keep .grad (autograd accumulation)

<a id="a62"></a>**A62** · violated · disposable_script · target `nnscaler/runtime/module.py:_init_from_module` (`_init_from_module`)

> Right after parallelize, replicas of a buffer are bitwise identical across ranks.

Notes: full/shard with a supplied instance + training-mode BN.

<a id="a103"></a>**A103** · held · direct_e2e · target `nnscaler/runtime/module.py:trim_merged_state_dict` (`trim_merged_state_dict`)

> Loading a full value into a value-split attribute stores value/val_chunks on each chunk, so the chunks sum to the value.

Notes: Shown by c4 (frozen buffer) and by the init load in c1 (step-0 loss is correct).

<a id="a157"></a>**A157** · violated · direct_e2e · target `nnscaler/runtime/module.py:merge_opt_state_dicts._merge_opt_zero` (`_merge_opt_zero`)

> A bucket has the same opt_idx (index in the flattened (reducer, bucket) enumeration) on every rank of its ZeRO subgroup

Notes: opt_idx comes from each rank's own self.reducers. A reducer whose ranks hold different sets of other reducers gets different opt_idx (c5/c6/c8)

<a id="a202"></a>**A202** · held · direct_e2e · target `nnscaler/runtime/module.py:save_params_hooks` (`save_params_hooks`)

> Saved views of gathered ZeRO-3 params are rebuilt from the re-gathered param in backward, including recompute replay.

Notes: r1_z3_recompute_shared OK.

<a id="a232"></a>**A232** · inconclusive · code_reading · target `nnscaler/runtime/module.py:save_params_hooks` (`save_params_hooks`)

> A tensor packed as (param, shape, stride, offset) is only unpacked after the generated backward_prefetch_param hook has re-gathered the param (otherwise as_strided reads the shard's base buffer)

Notes: Prefetch hooks sit on every activation output that requires grad, and autograd's seq-nr ordering runs them before the op's backward; I found no ordinary model that breaks this

<a id="a256"></a>**A256** · violated · direct_e2e · target `nnscaler/runtime/module.py:check_np_buffer_content` (`check_np_buffer_content`)

> Under FULL init every rank's instance matches npbuffer.pt.

Notes: only rank 0 traces/mutates its instance; rank 1 raises, c2

<a id="a288"></a>**A288** · held · direct_e2e · target `nnscaler/runtime/module.py:load_np_buffer_content + codegen` (`load_np_buffer_content`)

> A read-only stowed constant consumed by a tp-partitioned op gets the correct slice on each rank, and pp moves it to the consuming stage

Notes: c1 OK across tp -> merged -> pp

<a id="a333"></a>**A333** · violated · disposable_script · target `nnscaler/runtime/module.py:CubeModule.forward` (`forward`)

> Every param in _backward_prefetched_params has been evicted before the next forward

Notes: s2/s3: the param input of the custom op that gets no grad is never evicted

<a id="a334"></a>**A334** · held · code_reading · target `nnscaler/runtime/module.py:save_params_hooks` (`save_params_hooks`)

> The saved param of an op is gathered when its backward unpacks it (CPU, single backward)

Notes: Follows from the ready-queue sequence_nr ordering argument above

<a id="a340"></a>**A340** · violated · disposable_script · target `nnscaler/runtime/module.py:_post_init ('full')` (`_post_init`)

> all dp replicas of a persistent buffer start equal under 'full' with a supplied instance

Notes: BN stats rank0 post-trace, rank1 fresh; merge_state_dicts does not flag the conflict

<a id="a341"></a>**A341** · held · code_reading · target `nnscaler/runtime/module.py:check_np_buffer_content` (`check_np_buffer_content`)

> value-partition scaling in _init_from_module and _iter_np_buffer_content is identical (content / val_chunks on the same slicers)

Notes: same expression on both sides

<a id="a342"></a>**A342** · violated · direct_e2e · target `nnscaler/runtime/module.py:_ModuleTensorRegistry.find` (`find`)

> An owner found through the _base chain still holds the storage the saved view was taken from when unpack runs

Notes: on main/scw with a separate transpose op (c1_transpose); masked on fixall by x.detach() in _BackwardHook

<a id="a344"></a>**A344** · violated · direct_e2e · target `nnscaler/runtime/module.py:_post_init` (`_post_init`)

> All replicas of a non-persistent buffer start with the same value under every param_init_strategy

Notes: SHARD + supplied instance: rank 0 gets the post-trace value (c1b)

<a id="a351"></a>**A351** · held · disposable_script · target `nnscaler/runtime/module.py:save_params_hooks` (`save_params_hooks`)

> At unpack time the packed param is gathered (param.shape == full shape).

Notes: 0 evicted unpacks over 8 recompute / branch layouts on CPU.

<a id="a352"></a>**A352** · violated · disposable_script · target `nnscaler/runtime/module.py:ParallelModule._forward_prefetched_params` (not placed in the code)

> After backward, _forward_prefetched_params is empty (only currently gathered params are in it).

Notes: 1-4 stale evicted params remain (prefetch hooks add them, reducer post_grad_hook evicts without discarding). No numeric effect seen.

<a id="a358"></a>**A358** · violated · disposable_script · target `nnscaler/runtime/module.py:ParallelModule.train_step` (`train_step`)

> After train_step(samples), every parameter's .grad equals the gradient of this call's samples only ('gradients will be cleared in the beginning of this function').

Notes: Holds for params with a reducer. Violated for single-rank params (tp/pp with nproc == plan_ngpus).

<a id="a359"></a>**A359** · violated · disposable_script · target `nnscaler/runtime/module.py:CubeModule.zero_grad` (`zero_grad`)

> pm.zero_grad() resets the grads of all parameters, as nn.Module.zero_grad does.

Notes: Only reducer params are reset. The docstring says so, but this contradicts both the nn.Module contract and train_step's promise.

<a id="a386"></a>**A386** · held · code_reading · target `nnscaler/runtime/module.py:NonParallelModule._get_zero_metadata` (`_get_zero_metadata`)

> The ZeRO layout saved for non-parallel params (model_idx2opt_idx, opt_idx2ranks) is derived from the buckets actually built, not from ComputeConfig fields.

Notes: Only use_zero / zero_ngroups (sub_ranks) and the dedup group sizes come from the config. These match the Reducer for every config tested.

<a id="a391"></a>**A391** · held · direct_e2e · target `nnscaler/runtime/module.py:dedup_attrs` (`dedup_attrs`)

> Replicas of the same slicers are saved once, at the smallest rank, and the saved slicers cover the tensor.

Notes: l_z1_dedup OK

<a id="a392"></a>**A392** · held · direct_e2e · target `nnscaler/runtime/module.py:_get_zero_metadata` (`_get_zero_metadata`)

> Parameters in buckets come first in parameters_for_optimizer, and opt_idx2ranks per bucket matches the reducer's ZeRO subgroup.

Notes: merged/rank/sharded lifecycles OK with mixed buckets

<a id="a400"></a>**A400** · violated · disposable_script · target `nnscaler/runtime/module.py:ParallelModule.gather_state_dict` (`gather_state_dict`)

> Each rank holds at most one local attribute per original state-dict name

Notes: b_49 and b_24 on rank 0 in E2; only the last is used

<a id="a403"></a>**A403** · violated · disposable_script · target `nnscaler/runtime/module.py:_post_init` (`_post_init`)

> Right after parallelize, data-parallel replicas of every parameter are bitwise equal

Notes: FULL/SHARD with a supplied instance plus a param-mutating forward

<a id="a404"></a>**A404** · violated · code_reading · target `nnscaler/runtime/module.py:check_np_buffer_content` (`check_np_buffer_content`)

> FULL init checks consistency across ranks for every attribute initialized from the source

Notes: only non-persistent buffers are compared against npbuffer.pt; parameters and persistent buffers are not checked

<a id="a408"></a>**A408** · inconclusive · direct_e2e · target `nnscaler/runtime/module.py:_ModuleTensorRegistry.find` (`find`)

> A saved tensor mapped to a module param by find() reads the same data at unpack as it did at pack time (the param is gathered again before unpack)

Notes: ZeRO-3 + offload on GPU: main/scw mismatch, fixall OK; without offload OK everywhere

<a id="a413"></a>**A413** · violated · direct_e2e · target `nnscaler/runtime/module.py:dedup_attrs` (`dedup_attrs`)

> Slicers of one orig_name across all ranks are equal or disjoint

Notes: raises intersected slicers for full b + b[0:4]

<a id="a414"></a>**A414** · held · code_reading · target `nnscaler/runtime/module.py:trim_merged_state_dict` (`trim_merged_state_dict`)

> Every local attribute of a tid is filled from the merged state dict

Notes: tid_info is a list per tid

<a id="a416"></a>**A416** · held · direct_e2e · target `nnscaler/runtime/module.py:_iter_np_buffer_content` (`_iter_np_buffer_content`)

> Every non-persistent local attr is initialised from npbuffer.pt[meta.tid][meta.slicers], also when two attrs share one tid

Notes: c1_np_file/full/shard OK

<a id="a426"></a>**A426** · held · direct_e2e · target `nnscaler/runtime/module.py:ParallelModule.load_merged_state_dict` (`load_merged_state_dict`)

> Every fullmap attribute that is not a non-persistent buffer must be loaded, so a dist_param_map value lost to a collision always raises unless the lost name is a non-persistent buffer.

Notes: c1 OK (dropped np buffer), c2 raises (dropped frozen param, which the IR treats as a persistent buffer).

<a id="a460"></a>**A460** · violated · disposable_script · target `nnscaler/runtime/module.py:_post_init (FULL)` (`_post_init`)

> With 'full' init, all data-parallel replicas start from identical parameters and buffers.

Notes: Each rank copies its local instance, and only rank 0's was traced.

<a id="a461"></a>**A461** · violated · direct_e2e · target `nnscaler/runtime/module.py:check_np_buffer_content` (`check_np_buffer_content`)

> npbuffer.pt equals the non-persistent buffers of a freshly constructed module.

Notes: It holds the post-trace value, so FULL init fails and FILE init starts one update ahead.

<a id="a473"></a>**A473** · held · disposable_script · target `nnscaler/runtime/module.py:_init_from_module` (`_init_from_module`)

> On CPU (gloo shim) the torch.device('cuda') context of the runtime capture does not change the dispatch count.

Notes: tensor literal snippet: same count; on real GPU the CPU-vs-CUDA fallback difference already breaks consistency (known).

<a id="a528"></a>**A528** · held · direct_e2e · target `nnscaler/runtime/module.py:postevict_param under recompute replay` (`postevict_param`)

> Re-running prefetch_param/postevict_param inside the backward replay under ZeRO-3 does not corrupt gradients.

Notes: c1 and c5 OK.

<a id="a530"></a>**A530** · violated · direct_e2e · target `nnscaler/runtime/module.py:merge_model_state_dicts` (`merge_model_state_dicts`)

> merge_state_dicts succeeds on the state dicts of any accepted plan after training

Notes: dp + use_zero=3 + BatchNorm1d: Conflict in merging bn.running_mean

<a id="a539"></a>**A539** · violated · disposable_script · target `nnscaler/runtime/module.py:_scale_loss + wrapnn SyncBN` (`_scale_loss`)

> A microbatch flagged dummy on one rank has no influence on the gradients, weights or buffers of the real microbatches of other ranks

Notes: SyncBN's forward all-gather and backward all-reduce include the dummy's samples; the loss*0 scaling does not remove its effect through the statistics.

## nnscaler/runtime/muon_optimizer.py

<a id="a31"></a>**A31** · held · disposable_script · target `nnscaler/runtime/muon_optimizer.py:MuonMixin.state_dict/_unflatten_state` (`state_dict`, `_unflatten_state`)

> Muon momentum buffers flattened per ZeRO chunk merge (merge_state_dicts) and reload (load_merged_state_dict) into a different ZeRO layout without loss

Notes: hyb1.py lifecycle z1pl->nozero, nozero->z1pl, zero_ngroups 2 -> z1pl

## nnscaler/runtime/utils.py

<a id="a381"></a>**A381** · held · code_reading · target `nnscaler/runtime/utils.py:split_array_min_max` (`split_array_min_max`)

> keep_order=True returns exactly g contiguous groups whose max sum is minimal

Notes: forced-singleton rule guarantees g groups; greedy with feasible limit never exceeds g

## nnscaler/utils.py

<a id="a534"></a>**A534** · held · disposable_script · target `nnscaler/utils.py:StepwiseConfig.steps_per_period` (`steps_per_period`)

> Per-epoch step counts equal the grouping done by _global_batch_iterator for int and dict update_freq, including partial last steps

Notes: ga=2 with len 5, and ga {0:1,3:2} with len 5

## (no file)

<a id="a177"></a>**A177** · violated · disposable_script · target `replicated ParallelModule inputs (non-end2end)` (not placed in the code)

> A replicated input of a tp ParallelModule must have the same requires_grad on every plan rank, otherwise the backward collective deadlocks

Notes: user-side SPMD inconsistency (first c3 run hangs); not an nnScaler bug

<a id="a212"></a>**A212** · held · direct_e2e · target `nnscaler/codegen (dp)` (not placed in the code)

> Under dp with plan_ngpus=1, view-producing ops are emitted as true views, so aliasing semantics match PyTorch

Notes: dp_sweep OK on fixall

<a id="a234"></a>**A234** · violated · direct_e2e · target `graph/gener adapter insertion` (not placed in the code)

> An in-place op's input aliases the user tensor it aliases in PyTorch (param view)

Notes: pas_tp chunk/all_gather around FullSlice materialises a copy; the write is lost (c8)

<a id="a282"></a>**A282** · violated · code_reading · target `nnscaler/graph (parser/segment/schedule)` (not placed in the code)

> nnScaler rejects an in-place write to a buffer or parameter when the buffer has a grad-saving consumer in a stage with more than one microbatch in flight.

Notes: grep of graph/schedule, segment.py, graph.py, execplan and fn_plan.py found no in-place/attribute-mutation check; every plan is accepted.

<a id="a394"></a>**A394** · held · direct_e2e · target `nnscaler/codegen (Size IRPyFunc)` (not placed in the code)

> A shape read by user code (h.shape[0]) is evaluated at runtime even if its value track was made constant

Notes: gencode emits builtins.getattr(t,'shape')[0]; no silent reshape in dp

<a id="a425"></a>**A425** · violated · direct_e2e · target `harness/PyTorch Module._apply` (not placed in the code)

> module.to(dtype) keeps buffer ties

Notes: PyTorch semantics: a float32 tied buffer becomes two buffers after .to(float64), in the reference too; not an nnScaler bug

<a id="a446"></a>**A446** · held · disposable_script · target `tp adapters + callback` (not placed in the code)

> Every tp rank of the consuming stage gets the full (not partial) input gradient

Notes: batch split and replicated-input/col-split weight

<a id="a488"></a>**A488** · held · disposable_script · target `nnscaler/graph/parser (custom op annotation)` (not placed in the code)

> Inner identifiers in a bracket are never partitioned (auto '^')

Notes: probes/p_anno.py printed 'b (h e^) d -> b h e^ d'

<a id="a508"></a>**A508** · held · disposable_script · target `torch.fx tracer + _safe_repr_value` (not placed in the code)

> numpy scalars that are not Python-number subclasses never reach codegen

Notes: fx create_arg raises NotImplementedError for np.int64/np.float32

<a id="a574"></a>**A574** · held · direct_e2e · target `nnscaler/codegen (chunk/allgather_split)` (not placed in the code)

> Intra-stage chunk/allgather reshards on a wrongly-constant dim stay correct for other runtime lengths

Notes: these prims carry no shape kwarg
