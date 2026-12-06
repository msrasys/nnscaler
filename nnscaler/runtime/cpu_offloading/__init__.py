# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""CPU offloading for explicitly stored activations and compiled autograd regions."""
from ..activation_config import CPUOffloadConfig
from .module import activation_offload_pool_stats, mark_activation_resident
from .store import ActivationHandle, ActivationStore

__all__ = [
    'CPUOffloadConfig', 'ActivationHandle', 'ActivationStore',
    'activation_offload_pool_stats', 'mark_activation_resident',
]
