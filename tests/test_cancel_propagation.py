"""Tests for persisted cross-instance cancellation propagation."""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from aegis_agent.service import (
    ExecutionService,
    RunCancelled,
    RunStatus,
    SQLiteRunStore,
)


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-cancel-propagation-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class BlockingCancelRunner:
    """Waits for cancellation; records a side effect only if it times out."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.side_effect_ran = threading.Event()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls += 1
        self.started.set()
        deadline = time.monotonic() + 10.0
        while (
            not cancellation_token.cancelled
            and not self.release.is_set()
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        if cancellation_token.cancelled:
            raise RunCancelled(cancellation_token.reason or "cancelled")
        self.side_effect_ran.set()
        return {"side_effect": input_value}


def _wait_for_status(service, run_id, status, timeout=3.0):
    deadline = time.monotonic() + timeout
    record = service.get(run_id)
    while time.monotonic() < deadline:
        if record is not None and record.status == status:
            return record
        time.sleep(0.01)
        record = service.get(run_id)
    return record


def _read_cancel_columns(db_path, run_id):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT cancel_requested_at, cancel_reason FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()


def test_cancel_propagates_from_other_instance(run_dir):
    db_path = run_dir / "cancel-propagation.db"
    runner = BlockingCancelRunner()
    service_b = ExecutionService(
        db_path,
        runner=runner,
        instance_id="instance-b",
        heartbeat_ttl=60.0,
        run_heartbeat_interval=0.05,
        reconcile_interval=30.0,
    )
    service_a = ExecutionService(
        db_path,
        runner=runner,
        instance_id="instance-a",
        heartbeat_ttl=60.0,
        run_heartbeat_interval=0.05,
        reconcile_interval=30.0,
    )
    try:
        created = service_a.submit("long-running")
        assert runner.started.wait(3.0)
        running = _wait_for_status(service_b, created.id, RunStatus.running)
        assert running is not None and running.status == RunStatus.running

        cancelled = service_b.cancel(
            created.id, reason="stop from b", wait_timeout=5.0
        )
        assert cancelled is not None
        assert cancelled.status == RunStatus.cancelled
        assert cancelled.error == "stop from b"
        assert runner.side_effect_ran.is_set() is False

        events = service_a.list_events(created.id, limit=100)
        cancel_events = [e for e in events if e.type == "run.cancel_requested"]
        assert len(cancel_events) == 1
        assert cancel_events[0].payload == {
            "status": "running",
            "reason": "stop from b",
        }
        assert cancel_events[0].is_terminal is False

        # Repeating the cancel via B is idempotent: no second request event.
        repeat = service_b.cancel(
            created.id, reason="stop again", wait_timeout=1.0
        )
        assert repeat is not None
        assert repeat.status == RunStatus.cancelled
        events_after = service_a.list_events(created.id, limit=100)
        assert [
            e for e in events_after if e.type == "run.cancel_requested"
        ] == cancel_events
    finally:
        runner.release.set()
        service_a.close()
        service_b.close()


def test_request_cancel_idempotent_and_none_cases(run_dir):
    db_path = run_dir / "store-cancel.db"
    store = SQLiteRunStore(db_path)
    try:
        run, _ = store.create_run("work")
        # Queued runs are not cancellable through request_cancel.
        assert store.request_cancel(run.id, "too early") is None
        assert store.get_cancel_requests([run.id]) == {}

        assert store.claim_run(run.id, instance_id="instance-x") is True
        first = store.request_cancel(run.id, "first reason")
        assert first is not None
        assert first.status == RunStatus.running
        assert store.get_cancel_requests([run.id]) == {run.id: "first reason"}
        first_ts = _read_cancel_columns(db_path, run.id)[0]
        assert first_ts is not None

        repeat = store.request_cancel(run.id, "second reason")
        assert repeat is not None
        assert repeat.status == RunStatus.running
        assert store.get_cancel_requests([run.id]) == {run.id: "first reason"}
        assert _read_cancel_columns(db_path, run.id) == (first_ts, "first reason")

        cancel_events = [
            e
            for e in store.list_events(run.id, limit=100)
            if e.type == "run.cancel_requested"
        ]
        assert len(cancel_events) == 1
        assert cancel_events[0].payload == {
            "status": "running",
            "reason": "first reason",
        }
        assert cancel_events[0].is_terminal is False

        # waiting_approval is active and yields a non-terminal request event.
        waiting, _ = store.create_run("needs approval")
        assert store.claim_run(waiting.id, instance_id="instance-x") is True
        marked = store.mark_waiting_approval(waiting.id, "apr-1", "tool")
        assert marked is not None and marked.status == RunStatus.waiting_approval
        requested_waiting = store.request_cancel(waiting.id, "nope")
        assert requested_waiting is not None
        assert requested_waiting.status == RunStatus.waiting_approval
        waiting_events = [
            e
            for e in store.list_events(waiting.id, limit=100)
            if e.type == "run.cancel_requested"
        ]
        assert len(waiting_events) == 1
        assert waiting_events[0].payload == {
            "status": "waiting_approval",
            "reason": "nope",
        }
        assert waiting_events[0].is_terminal is False
        assert store.get_cancel_requests([waiting.id]) == {waiting.id: "nope"}

        # Once terminal, request_cancel returns None and requests disappear.
        assert store.mark_cancelled(run.id, "first reason") is not None
        assert store.request_cancel(run.id, "late") is None
        assert store.get_cancel_requests([run.id, waiting.id]) == {
            waiting.id: "nope"
        }

        assert store.request_cancel("missing-run", "x") is None
        assert store.get_cancel_requests([]) == {}
    finally:
        store.close()


@pytest.mark.parametrize("legacy_unique", [False, True])
def test_existing_db_migration_adds_cancel_columns(run_dir, legacy_unique):
    db_path = run_dir / f"legacy-{legacy_unique}.db"
    key_decl = "TEXT UNIQUE" if legacy_unique else "TEXT"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            f"""
            CREATE TABLE runs (
                id TEXT PRIMARY KEY,
                idempotency_key {key_decl},
                status TEXT NOT NULL,
                input TEXT NOT NULL,
                result TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                owner TEXT,
                instance_id TEXT,
                heartbeat_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO runs
                (id, idempotency_key, status, input, created_at,
                 updated_at, owner, instance_id, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-run",
                "legacy-key",
                "queued",
                '"old input"',
                "2024-01-01T00:00:00+00:00",
                "2024-01-01T00:00:00+00:00",
                "legacy-owner",
                "legacy-instance",
                "2024-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    store = SQLiteRunStore(db_path)
    try:
        record = store.get_run("legacy-run")
        assert record is not None
        assert record.status == RunStatus.queued
        assert record.input == "old input"
        assert record.owner == "legacy-owner"
        assert record.instance_id == "legacy-instance"
        assert record.heartbeat_at == "2024-01-01T00:00:00+00:00"
    finally:
        store.close()

    conn = sqlite3.connect(db_path)
    try:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        assert {"cancel_requested_at", "cancel_reason"} <= columns
    finally:
        conn.close()