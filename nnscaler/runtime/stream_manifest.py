# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""The backend decisions that affect a rank's generated stream schedule."""

import json

from .async_op import registered_async_ops
from .checkpoint_tail import registered_checkpoint_tails


_HEADER = '# nnscaler-stream-backends: '


class BackendRequirements:
    """Resolve against the parent compiler's registry snapshot, including in workers."""

    def __init__(self, async_ops, checkpoint_tails):
        self._async_ops = async_ops
        self._checkpoint_tails = checkpoint_tails
        self._anchors = {}
        self._tails = {}

    def async_op(self, signature, *, backward=False, required=True):
        capability = self._async_ops.get(signature)
        if capability is None:
            if required:
                raise ValueError(f'{signature}: stream anchor requires a registered async operator')
            self._anchors[signature] = None
            return False
        supports_backward, abi = capability
        if backward and not supports_backward:
            raise ValueError(f'{signature}: backward window requires register_async_op(..., supports_backward=True)')
        previous = self._anchors.get(signature)
        self._anchors[signature] = [backward or (previous is not None and previous[0]), abi]
        return True

    def checkpoint_tail(self, key):
        edge = self._checkpoint_tails.get(key)
        self._tails[key] = list(edge) if edge is not None else None
        return edge[0] if edge is not None else None

    def _manifest(self):
        # Record absent optional capabilities as well: registering one later
        # can turn an ordinary emitted call into a split or a short replay.
        return {'async': dict(sorted(self._anchors.items())),
                'tails': [[*key, edge] for key, edge in sorted(self._tails.items())]}

    def header(self):
        if self._anchors or self._tails:
            return _HEADER + json.dumps(self._manifest(), separators=(',', ':'))

    def load_check(self):
        if self._anchors or self._tails:
            return (f'stream_backend_requirements = {self._manifest()!r}\n'
                    'nnscaler.runtime.stream_manifest.verify_backend_requirements(stream_backend_requirements)')


def verify_backend_requirements(manifest):
    """Reject a missing or incompatible implementation before executing model code."""
    async_ops = registered_async_ops()
    for signature, required in manifest['async'].items():
        available = async_ops.get(signature)
        if required is None:
            compatible = available is None
        else:
            backward, abi = required
            compatible = available is not None and available[1] == abi and (not backward or available[0])
        if not compatible:
            raise ValueError(f'{signature}: generated async capability {required!r} no longer matches '
                             'the registered backend; regenerate the stream schedule')
    tails = registered_checkpoint_tails()
    for producer, consumer, edge in manifest['tails']:
        expected = tuple(edge) if edge is not None else None
        if tails.get((producer, consumer)) != expected:
            raise ValueError(f'{producer} -> {consumer}: registered checkpoint tail no longer matches '
                             'the generated stream schedule; regenerate it')


def verify_backend_file(path):
    """Inspect one rank's short compatibility header without importing generated code."""
    with path.open('r', encoding='utf-8') as stream:
        first_line = stream.readline()
    if first_line.startswith(_HEADER):
        verify_backend_requirements(json.loads(first_line[len(_HEADER):]))
