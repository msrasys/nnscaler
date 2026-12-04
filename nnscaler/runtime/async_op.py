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

import torch

from . import backward
from .stream import input_stream_lifetime

# Public ABI for module placement, async transports, checkpoint replay and dW.
MODULE_STREAM_PROTOCOL_VERSION = 2
_operators = {}


@dataclass
class AsyncResult:
    value: Any
    wait: Callable[[], None]
    # Opt in only when the backend already protects every input/output storage
    # on both its private streams and the caller, including opaque owners.
    manages_lifetime: bool = False


def _completed():
    pass


def _protected_wait(wait, values):
    def join():
        try:
            wait()
        finally:
            with input_stream_lifetime(values, True):
                pass
    return join


class _TransportBinding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, transport, state, outputs, *inputs):
        ctx.transport, ctx.state = transport, state
        ctx.point = backward.capture_async_backward()
        return outputs

    @staticmethod
    def backward(ctx, *output_grads):
        if ctx.transport is None:
            raise RuntimeError('Transport backward state was released; use retain_graph=True for repeated backward')
        try:
            if ctx.point is not None:
                ctx.point.record_ready()
            gradients, wait = ctx.transport.adjoint(ctx.state, *output_grads)
            if wait is not None and not callable(wait):
                raise TypeError('Transport adjoint must return a callable wait or None')
            if wait is not None and not ctx.transport.manages_lifetime:
                wait = _protected_wait(wait, (ctx.state, output_grads, gradients))
            if not isinstance(gradients, tuple) or len(gradients) != len(ctx.needs_input_grad) - 3:
                if wait is not None:
                    wait()
                raise ValueError('Transport adjoint must return one gradient per positional input')
            return backward.finish_async_backward(ctx.point, wait, (None, None, None, *gradients))
        finally:
            keep_graph = getattr(torch._C._autograd, '_get_current_graph_task_keep_graph', None)
            if keep_graph is not None and not keep_graph():
                ctx.state = ctx.transport = None


class AsyncTransport:
    """Bind a forward transport and its adjoint to PyTorch autograd.

    Positional inputs are differentiable edges; keyword options are metadata.
    `submit(*inputs, **options)` returns (outputs, backward_state, wait).
    `adjoint(backward_state, *output_grads)` returns (input_grads, wait).
    Both return tuples of values; a synchronous result can use wait=None.
    The binding retains state by reference across retained backwards. State is
    backend-owned metadata with stable meaning; saved-tensor hooks and tensor
    version checks do not apply. Keep mutable aliases of model tensors out of it.
    A backend must protect its private-stream storage until its event is joined,
    and drain any unreported work if it raises before returning the event.
    """

    def __init__(self, submit, adjoint, *, manages_lifetime=False):
        if not callable(submit) or not callable(adjoint) or type(manages_lifetime) is not bool:
            raise TypeError('A transport requires submit and adjoint callbacks and a boolean lifetime contract')
        self._submit = submit
        self.adjoint = adjoint
        self.manages_lifetime = manages_lifetime

    def register(self, operator, *, submit=None, complete=None, abi=1):
        """Register a model operator as a scheduling anchor for this transport.

        Adapters may prepare routed inputs or unpack a structured result.
        The simple case binds exactly the original positional inputs. Keyword
        arguments are forward options and do not produce autograd edges.
        """
        if complete is None:
            def complete(prepared, *inputs, **options):
                return self.bind(prepared, *inputs)
        register_async_op(operator, submit=self.submit if submit is None else submit,
                          complete=complete, supports_backward=True, abi=abi)

    def submit(self, *inputs, **options):
        with torch.no_grad():
            outputs, state, wait = self._submit(*inputs, **options)
        if wait is not None and not callable(wait):
            raise TypeError('Transport submit must return a callable wait or None')
        if not isinstance(outputs, tuple):
            if wait is not None:
                if not self.manages_lifetime:
                    wait = _protected_wait(wait, (inputs, options, outputs, state))
                wait()
            raise TypeError('Transport outputs must be a tuple')
        return AsyncResult((outputs, state), _completed if wait is None else wait, self.manages_lifetime)

    def bind(self, prepared, *inputs, preparation=None):
        """Bind the submitted values to the current (possibly reordered) inputs."""
        # Protocol-v1 clients before the queue priority change pass preparation.
        outputs, state = prepared
        return backward.apply_async_backward(_TransportBinding, self, state, outputs, *inputs)

    @property
    def _nnscaler_async_op(self):
        return self.submit, self.bind

    def __call__(self, *inputs, **options):
        return PendingOp(self, inputs, options).complete(*inputs)


def register_async_op(operator, *, submit, complete, supports_backward=False, abi=1):
    """Register an imported Python operator's submit/complete implementation.

    ``complete(prepared_value, *inputs, **kwargs)`` must preserve the operator's
    values and gradients. It must use the supplied inputs for autograd, since
    the compiler can add backward ordering identities after submission.
    Set supports_backward for operations bound through AsyncTransport or an
    equivalent lower-level implementation. Bump abi when generated callers must change.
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
            _protected_wait(result.wait, (args, kwargs, result.value))()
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
