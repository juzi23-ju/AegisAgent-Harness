"""Explicit, bounded retry decisions for host backend adapters.

An exception's message is never used to infer whether side effects occurred.
Adapters may opt in only when they know the failed dispatch is safe to repeat.
Timeouts, authentication errors, and unknown outcomes remain host decisions.
"""
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
import math
import random
import time

from ..backends import BackendError


class BackendFailure(BackendError):
    def __init__(self, message, *, category='transient', retryable=False,
                 safe_to_retry=False, retry_after=None):
        if category not in ('transient', 'rate_limit', 'unavailable', 'authentication',
                            'permission', 'invalid_request', 'cancelled', 'timeout', 'unknown'):
            raise ValueError('unsupported backend failure category')
        if type(retryable) is not bool or type(safe_to_retry) is not bool:
            raise ValueError('retry signals must be boolean')
        if retry_after is not None and (type(retry_after) not in (int, float)
                                      or not math.isfinite(retry_after) or retry_after < 0):
            raise ValueError('retry_after must be finite and nonnegative')
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.safe_to_retry = safe_to_retry
        self.retry_after = retry_after

    def to_dict(self):
        return {'category': self.category, 'retryable': self.retryable,
                'safe_to_retry': self.safe_to_retry, 'retry_after': self.retry_after}


class RetryBudgetExceeded(BackendError):
    """Raised when a retry budget refuses a reservation before any failure."""


def classify_http_status(status):
    """Map an HTTP status code to a structured backend failure."""
    if type(status) is not int:
        raise ValueError('HTTP status must be an integer')
    if status == 429:
        return BackendFailure('HTTP 429', category='rate_limit',
                              retryable=True, safe_to_retry=True)
    if status in (500, 502, 503, 504):
        return BackendFailure(f'HTTP {status}', category='unavailable',
                              retryable=True, safe_to_retry=True)
    if status == 401:
        return BackendFailure('HTTP 401', category='authentication')
    if status == 403:
        return BackendFailure('HTTP 403', category='permission')
    if status in (400, 422):
        return BackendFailure(f'HTTP {status}', category='invalid_request')
    return BackendFailure(f'HTTP {status}', category='unknown')


def classify_failure(exc):
    if isinstance(exc, BackendFailure):
        return exc
    if isinstance(exc, PermissionError):
        category = 'permission'
    elif isinstance(exc, TimeoutError):
        category = 'timeout'
    elif isinstance(exc, (ConnectionError, OSError)):
        # Connection setup/reset failed before a response was observed.
        return BackendFailure(type(exc).__name__, category='transient',
                              retryable=True, safe_to_retry=True)
    else:
        category = 'unknown'
    return BackendFailure(type(exc).__name__, category=category)


def parse_retry_after(value, now=None):
    """Parse Retry-After seconds or an HTTP-date into a delay in seconds.

    Returns None for malformed, negative, or otherwise invalid values.
    HTTP-dates in the past clamp to 0.0.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            return None
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        pass
    else:
        if math.isfinite(seconds) and seconds >= 0:
            return float(seconds)
        return None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        target = parsed.timestamp()
    except (OverflowError, OSError, ValueError):
        return None
    if now is None:
        current = time.time()
    else:
        if type(now) not in (int, float) or not math.isfinite(now):
            return None
        current = now
    return max(0.0, target - current)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay: float = 1
    max_delay: float = 60
    jitter: float = .2
    full_jitter: bool = False
    multiplier: float = 2.0

    def __post_init__(self):
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 100:
            raise ValueError('max_retries must be an integer from 0 to 100')
        if type(self.full_jitter) is not bool:
            raise ValueError('full_jitter must be boolean')
        for name in ('base_delay', 'max_delay', 'jitter', 'multiplier'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(name+' must be finite and nonnegative')
        if (self.base_delay <= 0 or self.max_delay < self.base_delay
                or self.jitter > 1 or self.multiplier <= 0):
            raise ValueError('invalid retry delay or jitter bounds')

    def _backoff_bound(self, retry_number):
        try:
            factor = self.multiplier ** (retry_number - 1)
        except OverflowError:
            factor = math.inf
        base = self.base_delay * factor
        if not math.isfinite(base) or base > self.max_delay:
            return self.max_delay
        return base

    def delay(self, exc, retry_number, *, random_value=None):
        """Return a bounded delay, or None when a host decision is required."""
        if type(retry_number) is not int or retry_number < 1:
            raise ValueError('retry_number starts at 1')
        failure = classify_failure(exc)
        if (retry_number > self.max_retries or not failure.retryable or not failure.safe_to_retry
                or failure.category not in ('transient', 'rate_limit', 'unavailable')):
            return None
        if failure.retry_after is not None and failure.retry_after > self.max_delay:
            return None  # Never violate the server's minimum wait to fit our bound.
        value = random.random() if random_value is None else random_value
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('random_value must be between 0 and 1')
        base = self._backoff_bound(retry_number)
        if self.full_jitter:
            # Uniform in [0, min(max_delay, base_delay * multiplier**(n-1))].
            delay = base * value
        else:
            delay = min(self.max_delay, base * (1 + self.jitter * (2*value-1)))
        return max(failure.retry_after or 0, delay)

    def execute(self, fn, *, deadline=None, clock=time.monotonic, sleep=time.sleep,
                budget=None, random_value=None):
        """Run fn with at most max_retries+1 bounded retry attempts."""
        attempt = 0
        last_exc = None
        while True:
            attempt += 1
            now = clock()
            if deadline is not None and now >= deadline:
                if last_exc is not None:
                    raise last_exc
                raise TimeoutError('retry deadline exceeded')
            handle = None
            if budget is not None:
                handle = budget.reserve(attempt)
                if handle is False or handle is None:
                    if last_exc is not None:
                        raise last_exc
                    raise RetryBudgetExceeded('retry budget exhausted')
            try:
                result = fn()
            except Exception as exc:
                if budget is not None and handle is not None:
                    budget.settle(handle, False)
                last_exc = exc
                failure = classify_failure(exc)
                if (not failure.retryable or not failure.safe_to_retry
                        or failure.category not in ('transient', 'rate_limit', 'unavailable')):
                    raise
                retry_delay = self.delay(exc, attempt, random_value=random_value)
                if retry_delay is None:
                    raise
                now = clock()
                if deadline is not None and now + retry_delay > deadline:
                    raise
                sleep(retry_delay)
            except BaseException:
                if budget is not None and handle is not None:
                    budget.release(handle)
                raise
            else:
                if budget is not None and handle is not None:
                    budget.settle(handle, True)
                return result


class RetryExecutor:
    """Thin executor wrapper around a RetryPolicy."""

    def __init__(self, policy=None):
        self.policy = policy if policy is not None else RetryPolicy()

    def execute(self, fn, **kwargs):
        return self.policy.execute(fn, **kwargs)


def h4_retry_policy():
    return RetryPolicy(max_retries=2, base_delay=0.5, max_delay=8, full_jitter=True)


def next_retry(exc, retry_number, policy=None, *, now=None, random_value=None):
    delay = (policy or RetryPolicy()).delay(exc, retry_number, random_value=random_value)
    return None if delay is None else (time.time() if now is None else now) + delay