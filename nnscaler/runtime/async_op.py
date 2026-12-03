# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Separate an operator's asynchronous submission from its autograd binding.

The submit callback returns an AsyncResult. Its wait
callback joins the submitted work to the consuming stream. The complete callback
binds the original inputs to the prepared outputs, including their backward.
Backends must protect storage used on their private streams until that join.
"""

from dataclasses import dataclass
from typing import Any, Callable

from .stream import input_stream_lifetime

_operators = {}


@dataclass
class AsyncResult:
    value: Any
    wait: Callable[[], None]
    # Opt in only when the backend already protects every input/output storage
    # on both its private streams and the caller, including opaque owners.
    manages_lifetime: bool = False


def register_async_op(operator, *, submit, complete, supports_backward=False, abi=1):
    """Register an imported Python operator's submit/complete implementation.

    ``complete(prepared_value, *inputs, **kwargs)`` must preserve the operator's
    values and gradients. It must use the supplied inputs for autograd, since
    the compiler can add backward ordering identities after submission.
    Set supports_backward when the backend captures the backward launch point
    and notifies it before waiting. Bump abi when generated callers must change.
    """
    if not all(callable(fn) for fn in (operator, submit, complete)):
        raise TypeError('Async operator implementations must be callable')
    if type(supports_backward) is not bool or type(abi) is not int or abi < 1:
        raise ValueError('supports_backward must be a boolean and abi a positive integer')
    signature = f'{operator.__module__}.{operator.__name__}'
    implementation = (submit, complete)
    operator._nnscaler_async_op = implementation
    _operators[signature] = (supports_backward, abi)


def registered_async_ops():
    return _operators.copy()


class PendingOp:
    def __init__(self, operator, args, kwargs):
        try:
            submit, self._complete = operator._nnscaler_async_op
        except AttributeError as error:
            raise ValueError(f'{operator} has no async implementation') from error
        self._inputs = (args, kwargs)
        self._result = None
        self._waited = False
        self._closed = False
        result = submit(*args, **kwargs)
        if not isinstance(result, AsyncResult) or not callable(result.wait):
            raise TypeError('Async submission must return AsyncResult(value, wait)')
        if type(result.manages_lifetime) is not bool:
            raise TypeError('manages_lifetime must be a boolean')
        self._result = result

    def _wait(self):
        if not self._waited:
            self._waited = True  # A failed wait may already have consumed the backend event.
            self._result.wait()

    def complete(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError('An async operator can only complete once')
        try:
            self._wait()
            value = self._complete(self._result.value, *args, **kwargs)
        except BaseException as exc:
            self._close(exc)
            raise
        self.close()
        return value

    def close(self):
        """Keep submitted inputs/payload safe even if a side branch raises."""
        self._close(None)

    def _close(self, primary_error):
        if self._closed:
            return
        self._closed = True
        error = primary_error
        try:
            self._wait()
        except BaseException as exc:
            if error is None:
                error = exc
        try:
            if not self._result.manages_lifetime:
                with input_stream_lifetime((self._inputs, self._result.value), True):
                    pass
        except BaseException as exc:
            if error is None:
                error = exc
        finally:
            self._inputs = self._result = self._complete = None
        if error is not None and primary_error is None:
            raise error
