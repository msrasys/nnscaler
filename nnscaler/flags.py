#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""
Environment flags for compiling options
"""

import os


def _to_bool(s: str, default=False) -> bool:
    val = os.environ.get(s, default=default)
    return bool(int(val))


def _to_int(s: str, default=0) -> int:
    val = os.environ.get(s, default=default)
    return int(val)


class CompileFlag:
    # ================ compiling ========================
    # worker sleep in seconds
    worker_sleep = _to_int('WORKER_SLEEP')
    disable_intra_rvd = _to_bool('DISABLE_INTRA_RVD')
    disable_inter_rvd =  _to_bool('DISABLE_INTER_RVD')
    disable_comm_fusion = _to_bool('DISABLE_COMM_FUSION')

    visualize_plan = _to_bool('VISUALIZE_PLAN')

    # ============ code generation ===============
    use_nnfusion = _to_bool('USE_NNFUSION')
    module_streams = ()
    multi_stream_ops = ()
    max_pending_backward_tasks = 0
    use_jit = _to_bool('USE_JIT')
    disable_code_line_info = _to_bool('DISABLE_CODE_LINE_INFO')  # will add original code information in generated code, note that this will make trace slow
    # how to execute the functions during trace, available choices ['cpu', 'cuda', 'meta', 'cuda_run_cpu_offload', 'reuse_cache']
    trace_strategy = os.environ.get('TRACE_STRATEGY', default='cuda_run_cpu_offload')
    # Disable only the opt-in CPU fake-output cache; keep ordinary-op reuse.
    cache_cpu_fake_outputs = _to_bool('NNSCALER_CACHE_CPU_FAKE_OUTPUTS', True)
    # Copy large dense tensors between CUDA and pageable host memory through pinned buffers
    # while tracing; the driver's pageable path can be several times slower. 0 disables it.
    trace_staged_copy = _to_bool('NNSCALER_TRACE_STAGED_COPY', True)
    trace_staged_copy_min_mb = _to_int('NNSCALER_TRACE_STAGED_COPY_MIN_MB', default=4)
    trace_staged_copy_chunk_mb = _to_int('NNSCALER_TRACE_STAGED_COPY_CHUNK_MB', default=128)
    trace_staged_copy_threads = _to_int('NNSCALER_TRACE_STAGED_COPY_THREADS', default=16)
    trace_staged_copy_huge_pages = _to_bool('NNSCALER_TRACE_STAGED_COPY_HUGE_PAGES', True)
    # Write initial weights in the background while partitioning and codegen run.
    async_attr_save = _to_bool('NNSCALER_ASYNC_ATTR_SAVE', True)
    # Maximum concurrent initial-weight shard writes during parsing. Use 1 for serial saves.
    attr_save_workers = _to_int('ATTR_SAVE_WORKERS', default=8)
    # reduce scatter adapter can reduce the communication cost, and improve the performance
    # but sometimes it may cause communication bugs, so we provide an option to enable/disable it
    disable_reduce_scatter_adapter = _to_bool('DISABLE_REDUCE_SCATTER_ADAPTER', False)

    # ============== runtime ====================
    dev_mode = _to_bool('SINGLE_DEV_MODE')  # allow to use python xx.py
    async_comm = _to_bool('ASYNC_COMM')
    line_timer = _to_bool('LINE_TIMER')
    # Pseudo-free sent pipeline outputs after their p2p send has completed.
    # Set PIPELINE_OUTPUT_PSEUDO_FREE=0 to disable it.
    pipeline_output_pseudo_free = _to_bool('PIPELINE_OUTPUT_PSEUDO_FREE', True)

    # ============== reducer ==================
    # use zero optimization on optimizer status.
    # to cooperate with zero, user needs to call `model.parameters_for_optimizer()`
    # to get parameters for optimizer, and `model.gather_params()` after `optimizer.step()`
    use_zero = _to_int('USE_ZERO')
    # use async communication to overlap gradient synchronization and backward computation
    async_reducer = _to_bool('ASYNC_REDUCER')  # use async reducer
    # maximal reducer weight bytes for one allreduce (only effective for async):
    # default 0 means using the default value in reducer
    max_reducer_bucket = _to_int('MAX_REDUCER_BUCKET', default=0)
    # perform reducer op on gradients, can be sum, avg, mean, max, min. Default is sum
    reducer_op = os.environ.get('REDUCER_OP', default='sum')
    # zero_ngroups is the number of subgroups in each original ZeRO gruop (e.g., weights reducer)
    # ZeRO subgroup is obtained by dividing the original ZeRO group by zero_ngroups
    # it helps reduce communication cost of allgather weights in ZeRO, but increase the weights'
    # optimization states on each GPU.
    zero_ngroups = _to_int('ZERO_NUM_GROUPS', default=1)
    # whether to use reduce scatter for zero (default False).
    # By default we use `allreduce` for zero, which is due to
    # 1) `reduce_scatter` will make some parameters have stale gradient after synchronization,
    #    hence break the consistency of `.data` and `.grad` of parameters. Need to be careful when using optimizer.
    # 2) `reduce_scatter`` doesn't significantly improve performance comparing with `allreduce`.
    zero_use_reduce_scatter = _to_bool('ZERO_USE_REDUCE_SCATTER')
    # whether to use parameter level sharding in zero (default False).
    # This option controls the granularity of sharding parameters in ZeRO.
    # If set to True, gradients/parameters/optimizer states will be sharded at parameter level.
    # If set to False, they will be sharded at element level.
    # NOTE: parameter level sharding may introduce paddings
    # to make sure all devices have the same size of tensor, which may waste some memory.

    # You must set it to True when Muon optimizer is used.
    zero_param_level_sharding = _to_bool('ZERO_PARAM_LEVEL_SHARDING')

    # whether to generate weight reducers for replicated weights.
    # When True, replicated weights will also go through all-reduce and divide by nreplicas,
    # ensuring gradient consistency across ranks. Default is False (original behavior).
    reducer_replicated_params = _to_bool('REDUCER_REPLICATED_PARAMS')

    # use automate mixture precision training, where weights, gradients
    # and optimizer status are kept in its original data type (can be float32),
    # but some of the forward operators will be converted to float16.
    use_amp = _to_bool('USE_AMP')

    # Traditionally, PP schedules only schedule the 'forward' and 'backward' step
    # (call these FB schedules).
    # The Zero Bubble schedule suggests that separating Backward into 'dInput' and 'dWeight' portions
    # allows for finer-grained scheduling and reduction of pipeline bubbles
    # (call these FBW schedules).
    # this flag controls whether to use FBW schedules or FB schedules.
    # Default is False (FB schedules).
    use_fbw = _to_bool('USE_FBW')


class RuntimeFlag:

    # if True, skip model.zero_grad().
    # when applying gradient accumulation,
    # this flag should be set to True at the first accumulation step,
    # and set to False at other accumulation steps.
    # By default False, which means the gradients of parameters in the reducers
    # will be zeroed at the beginning of every iteration.
    skip_zero_grad: bool = False

    # if True, skip reducer.sync_grads().
    # when applying gradient accumulation,
    # this flag should be set to True at the last accumulation step,
    # .and set to False at other accumulation steps.
    # By default False, which means the gradients will be reduced at the end of every iteration.
    skip_reducer: bool = False
