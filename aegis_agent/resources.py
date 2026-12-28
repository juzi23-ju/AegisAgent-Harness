"""Optional run-wide deadline and durable model/tool/MCP budget authority."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time
from uuid import uuid4

_scope = ContextVar('aegis_resource_scope', default=None)
_active = ContextVar('aegis_resource_dimensions', default=frozenset())


@contextmanager
def resource_scope(scope):
    parent = _scope.get()
    if parent is not None and parent is not scope:
        raise ValueError('nested execution must retain the parent resource authority')
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


class ResourceScope:
    def __init__(self, ledger, account, *, timeout, token_reservation=0, cost_reservation=0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be positive and finite')
        if type(token_reservation) is not int or token_reservation < 0:
            raise ValueError('token_reservation must be nonnegative')
        self.ledger, self.account = ledger, account
        self.deadline = time.monotonic() + timeout
        self.token_reservation = token_reservation
        if not math.isfinite(cost_reservation) or cost_reservation < 0:
            raise ValueError('cost_reservation must be nonnegative and finite')
        self.cost_reservation = cost_reservation

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('shared execution deadline exceeded')
        return remaining

    def reserve(self, kind):
        remaining = self.remaining()
        dimension = 'model_calls' if kind == 'model' else 'tool_calls'
        amounts = {dimension: 1, 'seconds': remaining}
        if kind == 'model':
            limits = self.ledger.snapshot(self.account)['limits']
            if limits.get('tokens') is not None and not self.token_reservation:
                raise ValueError('bounded model execution requires an explicit token reservation')
            amounts['tokens'] = self.token_reservation
            if limits.get('cost') is not None and not self.cost_reservation:
                raise ValueError('bounded model execution requires an explicit cost reservation')
            amounts['cost'] = self.cost_reservation
        key = 'resource:' + uuid4().hex
        self.ledger.reserve(self.account, key, amounts)
        return key, dimension, time.monotonic()

    def settle(self, reservation, *, result=None, failed=False):
        key, dimension, started = reservation
        usage = {dimension: 1, 'seconds': max(0, time.monotonic() - started)}
        unknown = set()
        if dimension == 'model_calls':
            reported = getattr(result, 'usage', None)
            tokens = reported.get('total_tokens') if isinstance(reported, dict) else getattr(reported, 'total_tokens', None)
            if type(tokens) in (int, float) and math.isfinite(tokens) and tokens >= 0:
                usage['tokens'] = tokens
            else:
                unknown.add('tokens')
            cost = reported.get('cost') if isinstance(reported, dict) else getattr(reported, 'cost', None)
            if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0:
                usage['cost'] = cost
            else:
                unknown.add('cost')
        self.ledger.settle(self.account, key, usage, unknown=unknown)


async def run_async_resource(kind, invoke, *, timeout=None):
    scope = _scope.get()
    dimension = 'model_calls' if kind == 'model' else 'tool_calls'
    if scope is None:
        return await asyncio.wait_for(invoke(), timeout) if timeout is not None else await invoke()
    remaining = scope.remaining()
    if timeout is not None:
        remaining = min(remaining, timeout)
    if dimension in _active.get():
        return await asyncio.wait_for(invoke(), remaining)
    reservation = scope.reserve(kind)
    token = _active.set(_active.get() | {dimension})
    result = None
    try:
        result = await asyncio.wait_for(invoke(), remaining)
        return result
    finally:
        _active.reset(token)
        scope.settle(reservation, result=result)


class _BudgetedStream:
    def __init__(self, stream, scope, reservation):
        self.stream, self.scope, self.reservation = stream, scope, reservation
        self.usage_result = None
        self.closed = False

    def __iter__(self):
        try:
            for chunk in self.stream:
                self.scope.remaining()
                if getattr(chunk, 'usage', None) is not None:
                    self.usage_result = chunk
                yield chunk
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                close = getattr(self.stream, 'close', None)
                if close:
                    close()
            finally:
                self.scope.settle(self.reservation, result=self.usage_result)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def model_call(create, **kwargs):
    scope = _scope.get()
    if scope is None:
        return create(**kwargs)
    reservation = scope.reserve('model')
    result = None
    stream = False
    try:
        timeout = kwargs.get('timeout')
        remaining = scope.remaining()
        kwargs['timeout'] = min(timeout, remaining) if isinstance(timeout, (int, float)) else remaining
        result = create(**kwargs)
        try:
            scope.remaining()
        except TimeoutError:
            close = getattr(result, 'close', None)
            if kwargs.get('stream') and close:
                close()
            raise
        if kwargs.get('stream'):
            stream = True
            return _BudgetedStream(result, scope, reservation)
        return result
    finally:
        if not stream:
            scope.settle(reservation, result=result)
