#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

from typing import Any, Dict, List, TYPE_CHECKING, Literal, TypedDict, Optional
from pathlib import Path

import torch

if TYPE_CHECKING:
    from nnscaler.cli.trainer import Trainer
    from nnscaler.cli.trainer_args import AggregatedOutputs


class TrainStepMetrics(TypedDict):
    train_loss: float
    loss: float  # alias for train_loss
    lr: float
    gnorm: float
    train_wall: float  # wall time for training step


class ValMetrics(TypedDict):
    val_loss: float
    val_wall: float  # wall time for validation


class TrainHook:
    """
    Note: All hooks are called in all ranks, and the inputs of hooks are only the local data.
    """

    def after_setup(self, trainer: 'Trainer') -> None:
        """
        Called after trainer setup when run_mode == 'run'.
        When run_mode == 'compile', this hook will not be called.
        """

    def on_finalize(self, trainer: 'Trainer') -> None:
        """
        Called after training is done.
        """

    def on_train_start(self, trainer: 'Trainer') -> None:
        """Called at the beginning of training"""

    def on_train_end(self, trainer: 'Trainer') -> None:
        """Called at the end of training"""

    def on_val_start(self, trainer: 'Trainer') -> None:
        """Called at the beginning of validation"""

    def on_val_end(self, trainer: 'Trainer', val_loss: float) -> None:
        """Called at the end of validation"""

    def on_epoch_start(self, trainer: 'Trainer', epoch: int) -> None:
        """
        Called at the beginning of each epoch
        Args:
            epoch: the current epoch index
        """

    def on_epoch_end(self, trainer: 'Trainer', epoch: int) -> None:
        """
        Called at the end of each epoch
        Args:
            epoch: the current epoch index
        """

    def on_step_start(self, trainer: 'Trainer', epoch: int, idx: int) -> None:
        """
        Called at the beginning of each step
        Args:
            idx: the index of current step
        """

    def on_step_end(self, trainer: 'Trainer', epoch: int, idx: int, step_metrics: TrainStepMetrics, aggregated_outputs: 'AggregatedOutputs') -> None:
        """
        Called at the end of each step (validation and checkpoint saving are not included)
        Args:
            idx: the index of current step
            step_metrics: the metrics of the current step
            aggregated_outputs: the aggregated outputs of the current step
        """

    def on_train_step_start(self, trainer: 'Trainer', batches: List[Any]) -> None:
        """
        Called at the beginning of each training step
        Please note one train step may contain multiple batches
        Args:
            batches: the current batches
        """

    def on_train_step_end(self, trainer: 'Trainer', outputs: List[Any]) -> None:
        """
        Called at the end of each training step
        Args:
            outputs: the outputs of the train_step
        """

    def on_val_step_start(self, trainer: 'Trainer', batches: List[Any]) -> None:
        """
        Called at the beginning of each validating step
        Please note one val step may contain multiple batches
        Args:
            batches: the current batches
        """

    def on_val_step_end(self, trainer: 'Trainer', outputs: List[Any]) -> None:
        """
        Called at the end of each validating step
        Args:
            outputs: the outputs of the val_step
        """

    def after_aggregate_train_step_outputs(self, trainer: 'Trainer', aggregated_outputs: 'AggregatedOutputs', train_loss: float) -> None:
        """
        Called after aggregating outputs in train step
        Args:
            aggregated_outputs: the aggregated outputs
            train_loss: the loss of the current step
        """

    def after_aggregate_val_step_outputs(self, trainer: 'Trainer', aggregated_outputs: 'AggregatedOutputs', val_loss: float) -> None:
        """
        Called after aggregating outputs in val step
        Args:
            aggregated_outputs: the aggregated outputs
            val_loss: the loss of the current step
        """

    def before_zero_grad(self, trainer: 'Trainer') -> None:
        """
        Called before zero_grad
        """

    def after_zero_grad(self, trainer: 'Trainer') -> None:
        """
        Called after zero_grad
        """

    def before_sync_grad(self, trainer: 'Trainer') -> None:
        """
        Called before sync_shard_grad.
        TODO: Please note this can't be triggered correctly, because end2end mode is not supported.
        """

    def after_sync_grad(self, trainer: 'Trainer') -> None:
        """
        Called after sync_shard_grad
        """

    def before_gnorm_clip(self, trainer: 'Trainer') -> None:
        """
        Called before gradient clipping
        """

    def after_gnorm_clip(self, trainer: 'Trainer', gnorm: torch.Tensor) -> None:
        """
        Called after gradient clipping
        """

    def before_optimizer_step(self, trainer: 'Trainer') -> None:
        """
        Called before optimizer.step()
        """

    def after_optimizer_step(self, trainer: 'Trainer') -> None:
        """
        Called after optimizer.step()
        """

    def before_log_train_metrics(self, trainer: 'Trainer', step_metrics: TrainStepMetrics, aggregated_outputs: 'AggregatedOutputs') -> None:
        """
        Called before logging metrics.
        This is useful for modifying the metrics (inplace) before logging.
        Args:
            step_metrics: the metrics of the current step
            aggregated_outputs: the aggregated outputs of the current step
        """

    def before_log_val_metrics(self, trainer: 'Trainer', metrics: ValMetrics) -> None:
        """
        Called before logging validation metrics.
        This is useful for modifying the metrics (inplace) before logging.
        Args:
            metrics: the metrics of the current validation
        """

    def on_load_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        """
        Called after loading checkpoint.
        If you saved something with `on_save_checkpoint` this is
        your chance to restore this.

        Args:
            checkpoint: the checkpoint loaded. Its `model` and `optimizer` entries follow
                `checkpoint['train_args']['checkpoint']['save_type']`:
                merged: full dictionaries, or destination-local dictionaries when already
                trimmed for save_memory. Automatic rank-file migrations use this form.
                sharded / deduped: this rank's state dict,
                reshard: lists of source rank dictionaries when with_merged=False explicitly
                requests the rank-file representation and the layout changed.
        """

    def after_load_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        """
        Called after setting model/optimizer/etc from checkpoint.
        You can use this to restore some states for model/optimizer/etc that are not saved in the checkpoint.

        Args:
            checkpoint: the checkpoint loaded
        """

    def on_save_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        """
        Called before saving checkpoint.
        If you want to save something, you can add it to the checkpoint here.

        Args:
            checkpoint: the checkpoint to be saved
        """

    def on_expire_checkpoint(self, trainer: 'Trainer', step: int, checkpoint_dir: Path) -> None:
        """
        Called before expiring (deleting) checkpoint.
        If you want to do something before a checkpoint is deleted, you can do it here.

        Note: only local-rank 0 will call this hook.

        Args:
            step: the overall training step of the checkpoint to be expired
            checkpoint_dir: the directory that holds the checkpoint to be expired
        """


class AggregatedTrainHook(TrainHook):
    def __init__(self, hooks: List[TrainHook]):
        self.hooks = hooks

    def after_setup(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.after_setup(trainer)

    def on_finalize(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.on_finalize(trainer)

    def on_train_start(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.on_train_start(trainer)

    def on_train_end(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.on_train_end(trainer)

    def on_val_start(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.on_val_start(trainer)

    def on_val_end(self, trainer: 'Trainer', val_loss: float) -> None:
        for hook in self.hooks:
            hook.on_val_end(trainer, val_loss)

    def on_epoch_start(self, trainer: 'Trainer', epoch: int) -> None:
        for hook in self.hooks:
            hook.on_epoch_start(trainer, epoch)

    def on_epoch_end(self, trainer: 'Trainer', epoch: int) -> None:
        for hook in self.hooks:
            hook.on_epoch_end(trainer, epoch)

    def on_step_start(self, trainer: 'Trainer', epoch: int, idx: int) -> None:
        for hook in self.hooks:
            hook.on_step_start(trainer, epoch, idx)

    def on_step_end(self, trainer: 'Trainer', epoch: int, idx: int, step_metrics: TrainStepMetrics, aggregated_outputs: 'AggregatedOutputs') -> None:
        for hook in self.hooks:
            hook.on_step_end(trainer, epoch, idx, step_metrics, aggregated_outputs)

    def on_train_step_start(self, trainer: 'Trainer', batches: List[Any]) -> None:
        for hook in self.hooks:
            hook.on_train_step_start(trainer, batches)

    def on_train_step_end(self, trainer: 'Trainer', outputs: List[Any]) -> None:
        for hook in self.hooks:
            hook.on_train_step_end(trainer, outputs)

    def on_val_step_start(self, trainer: 'Trainer', batches: List[Any]) -> None:
        for hook in self.hooks:
            hook.on_val_step_start(trainer, batches)

    def on_val_step_end(self, trainer: 'Trainer', outputs: List[Any]) -> None:
        for hook in self.hooks:
            hook.on_val_step_end(trainer, outputs)

    def after_aggregate_train_step_outputs(self, trainer: 'Trainer', aggregated_outputs: 'AggregatedOutputs', train_loss: float) -> None:
        for hook in self.hooks:
            hook.after_aggregate_train_step_outputs(trainer, aggregated_outputs, train_loss)

    def after_aggregate_val_step_outputs(self, trainer: 'Trainer', aggregated_outputs: 'AggregatedOutputs', val_loss: float) -> None:
        for hook in self.hooks:
            hook.after_aggregate_val_step_outputs(trainer, aggregated_outputs, val_loss)

    def before_zero_grad(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.before_zero_grad(trainer)

    def after_zero_grad(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.after_zero_grad(trainer)

    def before_sync_grad(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.before_sync_grad(trainer)

    def after_sync_grad(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.after_sync_grad(trainer)

    def before_gnorm_clip(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.before_gnorm_clip(trainer)

    def after_gnorm_clip(self, trainer: 'Trainer', gnorm: torch.Tensor) -> None:
        for hook in self.hooks:
            hook.after_gnorm_clip(trainer, gnorm)

    def before_optimizer_step(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.before_optimizer_step(trainer)

    def after_optimizer_step(self, trainer: 'Trainer') -> None:
        for hook in self.hooks:
            hook.after_optimizer_step(trainer)

    def before_log_train_metrics(self, trainer: 'Trainer', step_metrics: TrainStepMetrics, aggregated_outputs: 'AggregatedOutputs') -> None:
        for hook in self.hooks:
            hook.before_log_train_metrics(trainer, step_metrics, aggregated_outputs)

    def before_log_val_metrics(self, trainer: 'Trainer', metrics: ValMetrics) -> None:
        for hook in self.hooks:
            hook.before_log_val_metrics(trainer, metrics)

    def on_load_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.on_load_checkpoint(trainer, checkpoint)

    def after_load_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.after_load_checkpoint(trainer, checkpoint)

    def on_save_checkpoint(self, trainer: 'Trainer', checkpoint: Dict[str, Any]) -> None:
        for hook in self.hooks:
            hook.on_save_checkpoint(trainer, checkpoint)

    def on_expire_checkpoint(self, trainer: 'Trainer', step: int, checkpoint_dir: Path) -> None:
        for hook in self.hooks:
            hook.on_expire_checkpoint(trainer, step, checkpoint_dir)


class TrainHookHost:
    def _get_hook_objects(self) -> List[Any]:
        """
        Return a list of objects that can be hooks (but not necessarily hooks)
        """
        ...

    def get_hooks(self) -> List[TrainHook]:
        """
        Return a list of TrainHook objects
        """
        hooks = {}
        visited = set()
        def _get_hooks(obj):
            if id(obj) in visited:
                return
            visited.add(id(obj))

            if isinstance(obj, TrainHook):
                hooks[id(obj)] = obj
            if isinstance(obj, TrainHookHost):
                for o in obj._get_hook_objects():
                    _get_hooks(o)

        _get_hooks(self)
        return list(hooks.values())
