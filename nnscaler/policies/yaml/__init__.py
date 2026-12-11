#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.

"""Declarative YAML policies compiled into ``OpPlan`` objects for ``nnscaler.policies.fn``."""

from .policy import from_yaml, load_spec, pas_yaml

__all__ = ['from_yaml', 'load_spec', 'pas_yaml']
