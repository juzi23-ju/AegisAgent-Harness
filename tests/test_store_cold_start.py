"""Tests for bounded SQLite cold-start initialization retries."""

import sqlite3

import pytest

from aegis_agent.sqlite_retry import is_sqlite_lock_error, retry_sqlite_init


def test_retry_sqlite_init_succeeds_after_two_locks():
    calls = []
    sleeps = []

    def operation():
        calls.append(1)
        if len(calls) <= 2:
            raise sqlite3.OperationalError("database is locked")
        return "initialized"

    result = retry_sqlite_init(
        operation,
        max_attempts=5,
        base_delay=0.01,
        max_delay=0.1,
        sleep=sleeps.append,
        random=lambda: 1.0,
    )

    assert result == "initialized"
    assert len(calls) == 3
    assert sleeps == [0.01, 0.02]


def test_retry_sqlite_init_raises_after_max_attempts():
    calls = []
    sleeps = []

    def always_locked():
        calls.append(1)
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        retry_sqlite_init(
            always_locked,
            max_attempts=3,
            base_delay=0.01,
            max_delay=0.1,
            sleep=sleeps.append,
            random=lambda: 1.0,
        )

    assert len(calls) == 3
    assert sleeps == [0.01, 0.02]


def test_retry_sqlite_init_does_not_retry_other_errors():
    calls = []
    sleeps = []

    def malformed():
        calls.append(1)
        raise sqlite3.OperationalError("no such table: missing")

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        retry_sqlite_init(malformed, sleep=sleeps.append)

    assert len(calls) == 1
    assert sleeps == []


def test_retry_sqlite_init_respects_total_duration_bound():
    now = [0.0]
    calls = []
    sleeps = []

    def always_locked():
        calls.append(1)
        raise sqlite3.OperationalError("database is locked")

    def advance(delay):
        sleeps.append(delay)
        now[0] += delay

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        retry_sqlite_init(
            always_locked,
            max_attempts=10,
            base_delay=0.01,
            max_delay=0.1,
            max_duration=0.015,
            sleep=advance,
            monotonic=lambda: now[0],
            random=lambda: 1.0,
        )

    assert len(calls) == 2
    assert sleeps == pytest.approx([0.01, 0.005])


def test_is_sqlite_lock_error_classification():
    assert is_sqlite_lock_error(sqlite3.OperationalError("database is locked"))
    assert is_sqlite_lock_error(sqlite3.OperationalError("database table is locked"))
    assert is_sqlite_lock_error(sqlite3.OperationalError("database is busy"))
    assert not is_sqlite_lock_error(sqlite3.OperationalError("no such table: x"))
    assert not is_sqlite_lock_error(sqlite3.IntegrityError("database is locked"))
    assert not is_sqlite_lock_error(RuntimeError("database is locked"))


def test_full_jitter_is_bounded_and_injectable():
    sleeps = []
    calls = []
    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise sqlite3.OperationalError('database is locked')
        return 1
    assert retry_sqlite_init(operation, base_delay=.1, max_delay=.15,
                             sleep=sleeps.append, random=lambda: .5) == 1
    assert sleeps == pytest.approx([.05, .075])
