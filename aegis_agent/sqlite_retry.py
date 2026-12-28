"""Bounded retry helper for SQLite cold-start initialization.

Two processes opening the same brand-new SQLite database can race on the
``PRAGMA journal_mode=WAL`` switch or on schema creation and receive
``sqlite3.OperationalError: database is locked`` even though ``busy_timeout``
is configured.  Initialization is idempotent, so retrying lock errors with a
bounded, increasing backoff is safe.  Non-lock errors are raised immediately.
"""

from __future__ import annotations

import sqlite3
import time
import random as _random
import math
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

DEFAULT_MAX_ATTEMPTS = 50
DEFAULT_BASE_DELAY_SECONDS = 0.01
DEFAULT_MAX_DELAY_SECONDS = 0.1
DEFAULT_MAX_DURATION_SECONDS = 5.0


def is_sqlite_lock_error(error: BaseException) -> bool:
    """Return True only for lock/busy ``OperationalError`` instances."""

    if not isinstance(error, sqlite3.OperationalError):
        return False
    message = str(error).strip().lower()
    return "locked" in message or "busy" in message


def retry_sqlite_init(
        operation: Callable[[], T],
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
        max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
        max_duration: float = DEFAULT_MAX_DURATION_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        random: Callable[[], float] = _random.random,
) -> T:
    """Run an idempotent SQLite initialization operation with bounded retry.

    Only ``sqlite3.OperationalError`` lock/busy failures are retried.  The
    attempt count, per-attempt delay, and total retry duration are all bounded.
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if not all(math.isfinite(v) for v in (base_delay, max_delay, max_duration)):
        raise ValueError('retry durations must be finite')
    if base_delay < 0 or max_delay < 0:
        raise ValueError("retry delays must be non-negative")
    if max_duration <= 0:
        raise ValueError("max_duration must be positive")

    deadline = monotonic() + max_duration
    last_error: sqlite3.OperationalError | None = None
    for attempt in range(1, max_attempts + 1):
        if attempt > 1 and monotonic() >= deadline:
            assert last_error is not None
            raise last_error
        try:
            return operation()
        except sqlite3.OperationalError as exc:
            if not is_sqlite_lock_error(exc) or attempt == max_attempts:
                raise
            last_error = exc
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise
            sample = random()
            if not 0 <= sample <= 1:
                raise ValueError('random sample must be between 0 and 1')
            sleep(min(delay * sample, remaining))
    assert last_error is not None
    raise last_error
