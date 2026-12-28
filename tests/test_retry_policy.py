"""Focused strategy-layer tests for H4 retry policy behavior."""
from datetime import datetime, timezone

import pytest

from aegis_agent.persistent.retries import (
    BackendFailure,
    RetryBudgetExceeded,
    RetryExecutor,
    RetryPolicy,
    classify_failure,
    classify_http_status,
    h4_retry_policy,
    parse_retry_after,
)


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeBudget:
    def __init__(self, limit=None):
        self.limit = limit
        self.reserved = []
        self.settled = []
        self.released = []

    def reserve(self, attempt):
        self.reserved.append(attempt)
        if self.limit is not None and attempt > self.limit:
            return False
        return object()

    def settle(self, handle, success):
        self.settled.append((handle, success))

    def release(self, handle):
        self.released.append(handle)


def retryable(message='transient', **kwargs):
    kwargs.setdefault('category', 'transient')
    return BackendFailure(message, retryable=True, safe_to_retry=True, **kwargs)


@pytest.mark.parametrize('status,category,retryable', [
    (429, 'rate_limit', True),
    (500, 'unavailable', True),
    (502, 'unavailable', True),
    (503, 'unavailable', True),
    (504, 'unavailable', True),
    (401, 'authentication', False),
    (403, 'permission', False),
    (400, 'invalid_request', False),
    (422, 'invalid_request', False),
    (418, 'unknown', False),
])
def test_classify_http_status(status, category, retryable):
    failure = classify_http_status(status)
    assert failure.category == category
    assert failure.retryable is retryable
    assert failure.safe_to_retry is retryable


def test_classify_http_status_rejects_non_integer():
    with pytest.raises(ValueError):
        classify_http_status('429')


def test_classify_failure_connections_are_safe_transient_retries():
    for exc in (ConnectionError('refused'), OSError('reset')):
        failure = classify_failure(exc)
        assert failure.category == 'transient'
        assert failure.retryable is True
        assert failure.safe_to_retry is True
    assert classify_failure(PermissionError('denied')).category == 'permission'
    assert classify_failure(TimeoutError('slow')).category == 'timeout'
    assert classify_failure(TimeoutError('slow')).retryable is False
    assert classify_failure(RuntimeError('unknown')).category == 'unknown'
    assert classify_failure(RuntimeError('unknown')).retryable is False


def test_timeout_and_unknown_are_not_auto_retried():
    policy = RetryPolicy()
    assert policy.delay(TimeoutError('slow'), 1) is None
    assert policy.delay(RuntimeError('boom'), 1) is None
    calls = []

    def fn():
        calls.append(1)
        raise TimeoutError('slow')

    with pytest.raises(TimeoutError):
        policy.execute(fn, clock=lambda: 0.0, sleep=lambda _: None)
    assert calls == [1]


def test_full_jitter_respects_injected_random_bounds_and_cap():
    policy = h4_retry_policy()
    assert policy.max_retries == 2
    assert policy.base_delay == 0.5
    assert policy.max_delay == 8
    assert policy.full_jitter is True
    failure = retryable()
    assert policy.delay(failure, 1, random_value=0) == 0.0
    assert policy.delay(failure, 1, random_value=1) == 0.5
    assert policy.delay(failure, 2, random_value=.5) == 0.5
    assert policy.delay(failure, 3, random_value=1) is None  # max_retries=2

    wide = RetryPolicy(max_retries=10, base_delay=1, max_delay=3,
                       full_jitter=True, multiplier=2)
    assert wide.delay(failure, 4, random_value=1) == 3
    assert wide.delay(failure, 4, random_value=.25) == .75


def test_default_policy_and_executor_remain_compatible():
    policy = RetryPolicy(max_retries=4, base_delay=2, max_delay=10, jitter=.2)
    failure = BackendFailure('unavailable', category='unavailable',
                             retryable=True, safe_to_retry=True)
    assert policy.delay(failure, 1, random_value=0) == 1.6
    assert policy.delay(failure, 1, random_value=1) == 2.4
    assert RetryExecutor(policy).policy is policy
    assert RetryPolicy().full_jitter is False
    assert RetryPolicy().multiplier == 2.0


def test_deadline_stops_before_sleep_that_would_cross_deadline():
    policy = RetryPolicy(max_retries=5, base_delay=1, max_delay=10,
                         jitter=0, full_jitter=False)
    clock = FakeClock()
    calls = []

    def fn():
        calls.append(clock.now)
        raise retryable('still unavailable', category='unavailable')

    with pytest.raises(BackendFailure):
        policy.execute(fn, deadline=2.5, clock=clock.time, sleep=clock.sleep)
    assert calls == [0.0, 1.0]
    assert clock.sleeps == [1.0]


def test_deadline_already_expired_raises_timeout_without_calling():
    policy = RetryPolicy()
    calls = []

    def fn():
        calls.append(1)
        return 'ok'

    with pytest.raises(TimeoutError):
        policy.execute(fn, deadline=0.0, clock=lambda: 0.0, sleep=lambda _: None)
    assert calls == []


def test_attempt_limit_is_max_retries_plus_one():
    policy = RetryPolicy(max_retries=2, base_delay=.5, max_delay=10, jitter=0)
    clock = FakeClock()
    calls = []

    def fn():
        calls.append(clock.now)
        raise retryable('fail')

    with pytest.raises(BackendFailure):
        policy.execute(fn, clock=clock.time, sleep=clock.sleep, random_value=.5)
    assert len(calls) == 3
    assert clock.sleeps == [0.5, 1.0]


def test_parse_retry_after_seconds_and_http_date():
    assert parse_retry_after(5) == 5.0
    assert parse_retry_after('7') == 7.0
    assert parse_retry_after(' 2.5 ') == 2.5
    assert parse_retry_after(0) == 0.0
    base = datetime(2015, 10, 21, 7, 28, 0, tzinfo=timezone.utc).timestamp()
    assert parse_retry_after('Wed, 21 Oct 2015 07:28:00 GMT', now=base - 30) == 30.0
    assert parse_retry_after('Wed, 21 Oct 2015 07:28:00 GMT', now=base + 10) == 0.0


@pytest.mark.parametrize('value', [None, True, -1, '-2', 'abc', '', 'nan',
                                   float('nan'), float('inf'), 'Wed, 99 Foo 2015 07:28:00 GMT'])
def test_parse_retry_after_invalid_returns_none(value):
    assert parse_retry_after(value, now=0) is None


def test_retry_after_seconds_and_date_are_used_in_execute():
    policy = RetryPolicy(max_retries=2, base_delay=1, max_delay=10, jitter=0)
    clock = FakeClock()
    failure = retryable('rate limited', category='rate_limit',
                        retry_after=parse_retry_after('3'))
    state = {'calls': 0}

    def fn():
        state['calls'] += 1
        if state['calls'] == 1:
            raise failure
        return 'done'

    assert policy.execute(fn, clock=clock.time, sleep=clock.sleep, random_value=0) == 'done'
    assert state['calls'] == 2
    assert clock.sleeps == [3.0]

    # Retry-After that exceeds max_delay terminates and preserves the original exception.
    clock2 = FakeClock()
    failure2 = retryable('long wait', category='rate_limit', retry_after=50)
    calls = []

    def fn2():
        calls.append(1)
        raise failure2

    with pytest.raises(BackendFailure) as info:
        policy.execute(fn2, clock=clock2.time, sleep=clock2.sleep)
    assert info.value is failure2
    assert calls == [1]
    assert clock2.sleeps == []


def test_retry_after_respects_deadline_before_sleeping():
    policy = RetryPolicy(max_retries=2, base_delay=1, max_delay=10, jitter=0)
    clock = FakeClock()
    failure = retryable('rate limited', category='rate_limit', retry_after=3)
    calls = []

    def fn():
        calls.append(1)
        raise failure

    with pytest.raises(BackendFailure) as info:
        policy.execute(fn, deadline=2.0, clock=clock.time, sleep=clock.sleep)
    assert info.value is failure
    assert calls == [1]
    assert clock.sleeps == []


def test_non_retryable_failure_propagates_without_sleep():
    policy = RetryPolicy(max_retries=3, base_delay=1, max_delay=10, jitter=0)
    clock = FakeClock()
    failure = classify_http_status(401)
    calls = []

    def fn():
        calls.append(1)
        raise failure

    with pytest.raises(BackendFailure) as info:
        policy.execute(fn, clock=clock.time, sleep=clock.sleep)
    assert info.value is failure
    assert calls == [1]
    assert clock.sleeps == []


def test_execute_success_after_retries_and_uses_retry_after_floor():
    policy = RetryPolicy(max_retries=2, base_delay=1, max_delay=10, jitter=0)
    clock = FakeClock()
    attempts = ['fail', 'rate', 'ok']
    calls = []

    def fn():
        calls.append(clock.now)
        mode = attempts.pop(0)
        if mode == 'fail':
            raise retryable('transient', category='unavailable')
        if mode == 'rate':
            raise retryable('rate', category='rate_limit', retry_after=3)
        return 'ok'

    assert policy.execute(fn, clock=clock.time, sleep=clock.sleep, random_value=0) == 'ok'
    assert len(calls) == 3
    assert clock.sleeps == [1.0, 3.0]
    assert clock.now == 4.0


def test_connection_error_is_retried_by_execute():
    policy = RetryPolicy(max_retries=1, base_delay=.5, max_delay=2, jitter=0)
    clock = FakeClock()
    calls = []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError('refused')
        return 'connected'

    assert policy.execute(fn, clock=clock.time, sleep=clock.sleep, random_value=.5) == 'connected'
    assert clock.sleeps == [0.5]


def test_budget_insufficient_terminates_without_more_attempts():
    policy = RetryPolicy(max_retries=3, base_delay=.5, max_delay=10, jitter=0)
    clock = FakeClock()
    budget = FakeBudget(limit=1)
    calls = []

    def fn():
        calls.append(1)
        raise retryable('fail')

    with pytest.raises(BackendFailure):
        policy.execute(fn, clock=clock.time, sleep=clock.sleep, budget=budget)
    assert calls == [1]
    assert budget.reserved == [1, 2]
    assert len(budget.settled) == 1 and budget.settled[0][1] is False
    assert clock.sleeps == [.5]


def test_budget_denied_before_first_attempt_raises_budget_error():
    policy = RetryPolicy()
    budget = FakeBudget(limit=0)
    calls = []

    def fn():
        calls.append(1)
        return 'ok'

    with pytest.raises(RetryBudgetExceeded):
        policy.execute(fn, budget=budget)
    assert calls == []


def test_budget_settles_successful_attempt():
    policy = RetryPolicy()
    budget = FakeBudget()
    result = policy.execute(lambda: 'ok', budget=budget)
    assert result == 'ok'
    assert budget.reserved == [1]
    assert len(budget.settled) == 1
    assert budget.settled[0][1] is True


def test_full_jitter_delay_passes_retry_after_floor():
    policy = h4_retry_policy()
    failure = retryable('rate', category='rate_limit', retry_after=1)
    assert policy.delay(failure, 1, random_value=0) == 1.0
    assert policy.delay(failure, 1, random_value=1) == 1.0


def test_invalid_policy_configuration_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(full_jitter=1)
    with pytest.raises(ValueError):
        RetryPolicy(multiplier=float('inf'))
    with pytest.raises(ValueError):
        RetryPolicy(multiplier=0)
