"""Regression tests for the third round of review fixes.

Covers:
1. Runtime periodic heartbeat reconciliation: expired/missing heartbeats are
   marked unknown with a run.unknown event, live heartbeats of this or another
   instance are spared, the scanner interval is configurable and the scanner
   thread stops on service close.
2. Atomic active-limit check when claiming queued runs: over-limit runs stay
   queued and are claimed later once capacity frees; concurrent claims cannot
   exceed max_active_runs.
3. Synchronous entry point (core.run_async_safely) returns promptly when a
   blocking sync tool hits its timeout instead of waiting for the default
   executor thread, and leaves no shared executor that delays later calls.
4. A 429 queue-full response does not pollute the idempotency key (no record is
   left behind, so the same key can be retried), and cancelling a queued run
   removes its queue item so it frees the queue slot and never executes.

All runners/tools are local fakes; no network or model calls are made.
"""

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

from aegis_agent.core import run_async_safely
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.service import (
    ExecutionService,
    RunLimitExceededError,
    RunStatus,
    SQLiteRunStore,
)
from aegis_agent.tools import AsyncToolDispatcher

ENV_KEYS = (
    "AEGIS_SERVICE_TOKENS",
    "AEGIS_SERVICE_TOKEN",
    "AEGIS_SERVICE_SUBJECT",
    "AEGIS_MAX_ACTIVE_RUNS",
    "AEGIS_MAX_QUEUED_RUNS",
    "AEGIS_MAX_SSE_CONNECTIONS",
    "AEGIS_REQUIRE_AUTH",
    "AEGIS_RUN_HEARTBEAT_TTL",
    "AEGIS_RUN_HEARTBEAT_TTL_SECONDS",
    "AEGIS_HEARTBEAT_TTL",
)


@pytest.fixture(autouse=True)
def _clean_service_env(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-review-fixes3-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class RecordingRunner:
    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls.append(input_value)
        return {"echo": input_value}


class BlockingRunner:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls += 1
        self.started.set()
        self.release.wait(timeout=10.0)
        return {"echo": input_value}


class GateRunner:
    """Blocks the first invocation until released and tracks concurrency."""

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls.append(input_value)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            if not self.release.is_set():
                self.release.wait(timeout=5.0)
            return {"echo": input_value}
        finally:
            with self._lock:
                self.active -= 1

    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def calls_snapshot(self) -> list:
        with self._lock:
            return list(self.calls)

    def max_concurrency(self) -> int:
        with self._lock:
            return self.max_active


def _test_client(app):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def _wait_for(predicate, timeout: float = 3.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


# -- 1. runtime periodic heartbeat recovery ----------------------------------


def test_runtime_reconcile_scans_stale_and_missing_heartbeats_with_events(run_dir):
    db_path = run_dir / "runtime-reconcile.db"
    seed = SQLiteRunStore(db_path)
    other, _ = seed.create_run("other-live", idempotency_key="other-live")
    assert seed.claim_run(other.id, instance_id="instance-A") is True
    seed.close()

    service = ExecutionService(
        db_path,
        runner=RecordingRunner(),
        instance_id="instance-B",
        heartbeat_ttl=60.0,
        reconcile_interval=0.05,
        start=True,
    )
    scanner = None
    try:
        assert service.reconciled == []
        # Several scan ticks pass; a fresh heartbeat is left untouched.
        time.sleep(0.15)
        live = service.get(other.id)
        assert live is not None
        assert live.status is RunStatus.running

        # Expire one other-instance heartbeat and create another active row
        # with a missing heartbeat while the service keeps running.
        with sqlite3.connect(db_path, timeout=10.0) as conn:
            conn.execute(
                "UPDATE runs SET heartbeat_at = ? WHERE id = ?",
                ("2000-01-01T00:00:00+00:00", other.id),
            )
            conn.commit()
        missing_store = SQLiteRunStore(db_path)
        missing, _ = missing_store.create_run("missing-heartbeat")
        assert missing_store.claim_run(
            missing.id, instance_id="instance-A"
        ) is True
        with sqlite3.connect(db_path, timeout=10.0) as conn:
            conn.execute(
                "UPDATE runs SET heartbeat_at = NULL WHERE id = ?",
                (missing.id,),
            )
            conn.commit()
        missing_store.close()

        def recovered() -> bool:
            first = service.get(other.id)
            second = service.get(missing.id)
            return (
                first is not None
                and first.status is RunStatus.unknown
                and second is not None
                and second.status is RunStatus.unknown
            )

        assert _wait_for(recovered), "runtime scanner did not recover stale rows"
        for run_id in (other.id, missing.id):
            record = service.get(run_id)
            assert record is not None
            assert record.status is RunStatus.unknown
            assert "heartbeat" in (record.error or "").lower()
            assert record.finished_at is not None
            event_types = [event.type for event in service.list_events(run_id)]
            assert "run.unknown" in event_types

        scanner = service._reconcile_thread
        assert scanner is not None and scanner.is_alive()
    finally:
        service.close()
    assert scanner is not None and not scanner.is_alive()
    assert service._reconcile_thread is None


def test_runtime_reconcile_keeps_live_own_running_row_and_stops_scanner(run_dir):
    runner = BlockingRunner()
    service = ExecutionService(
        run_dir / "runtime-live.db",
        runner=runner,
        instance_id="instance-own",
        heartbeat_ttl=0.5,
        run_heartbeat_interval=0.05,
        reconcile_interval=0.05,
        max_workers=1,
        start=True,
    )
    try:
        submitted = service.submit("long")
        assert runner.started.wait(timeout=3.0)
        # Wait well past the TTL while the heartbeat thread keeps it fresh.
        time.sleep(0.6)
        current = service.get(submitted.id)
        assert current is not None
        assert current.status is RunStatus.running
        event_types = [event.type for event in service.list_events(submitted.id)]
        assert "run.unknown" not in event_types
        runner.release.set()
        done = service.wait_for_terminal(submitted.id, timeout=3.0)
        assert done is not None and done.status is RunStatus.succeeded
    finally:
        runner.release.set()
        service.close()


def test_reconcile_interval_defaults_and_validation(run_dir):
    default = ExecutionService(
        run_dir / "default.db",
        runner=RecordingRunner(),
        heartbeat_ttl=60.0,
        start=False,
    )
    try:
        assert default.reconcile_interval == 30.0
    finally:
        default.close()

    half_ttl = ExecutionService(
        run_dir / "half.db",
        runner=RecordingRunner(),
        heartbeat_ttl=4.0,
        start=False,
    )
    try:
        assert half_ttl.reconcile_interval == 2.0
    finally:
        half_ttl.close()

    custom = ExecutionService(
        run_dir / "custom.db",
        runner=RecordingRunner(),
        heartbeat_ttl=60.0,
        reconcile_interval=0.25,
        start=False,
    )
    try:
        assert custom.reconcile_interval == 0.25
    finally:
        custom.close()

    with pytest.raises(ValueError):
        ExecutionService(
            runner=RecordingRunner(),
            reconcile_interval=0,
            start=False,
        )


# -- 2. atomic active-limit check when claiming ------------------------------


def test_store_claim_run_enforces_max_active_and_keeps_run_queued(run_dir):
    store = SQLiteRunStore(run_dir / "claim-limit.db")
    try:
        first, _ = store.create_run("first")
        second, _ = store.create_run("second")
        third, _ = store.create_run("third")

        assert store.claim_run(
            first.id, instance_id="i-1", max_active_runs=1
        ) is True
        assert store.claim_run(
            second.id, instance_id="i-1", max_active_runs=1
        ) is False
        still_queued = store.get_run(second.id)
        assert still_queued is not None
        assert still_queued.status is RunStatus.queued
        assert still_queued.started_at is None
        assert still_queued.instance_id is None
        event_types = [event.type for event in store.list_events(second.id)]
        assert "run.running" not in event_types

        # waiting_approval also counts as active.
        assert store.mark_waiting_approval(
            first.id, "apr-1", "tool"
        ) is not None
        assert store.claim_run(
            second.id, instance_id="i-1", max_active_runs=1
        ) is False

        # Once the active run finishes, the queued run can be claimed.
        assert store.mark_failed(first.id, "rejected") is not None
        assert store.claim_run(
            second.id, instance_id="i-1", max_active_runs=1
        ) is True
        assert store.get_run(second.id).status is RunStatus.running
        assert store.claim_run(
            third.id, instance_id="i-2", max_active_runs=1
        ) is False
        assert store.get_run(third.id).status is RunStatus.queued
    finally:
        store.close()


def test_service_claim_limit_keeps_extra_runs_queued_and_runs_serially(run_dir):
    runner = GateRunner()
    service = ExecutionService(
        run_dir / "claim-service.db",
        runner=runner,
        max_workers=3,
        max_active_runs=1,
        max_queued_runs=10,
        start=False,
    )
    try:
        first = service.submit("first")
        second = service.submit("second")
        third = service.submit("third")
        assert service._queue.qsize() == 3

        service.start()
        assert runner.started.wait(timeout=3.0)
        time.sleep(0.15)
        records = {record.id: record for record in service.list()}
        running = [
            record for record in records.values()
            if record.status is RunStatus.running
        ]
        queued = [
            record for record in records.values()
            if record.status is RunStatus.queued
        ]
        assert len(running) == 1
        assert len(queued) == 2
        assert runner.call_count() == 1
        assert {record.id for record in queued} == (
            {first.id, second.id, third.id} - {running[0].id}
        )

        runner.release.set()
        for run in (first, second, third):
            done = service.wait_for_terminal(run.id, timeout=5.0)
            assert done is not None
            assert done.status is RunStatus.succeeded
        assert runner.max_concurrency() == 1
        assert runner.call_count() == 3
        assert sorted(runner.calls_snapshot()) == ["first", "second", "third"]
    finally:
        runner.release.set()
        service.close()


# -- 3. synchronous entry timeout returns promptly ---------------------------


def _blocking_tool_dispatcher(started, release, finished):
    def blocking_tool(value):
        started.set()
        release.wait(timeout=2.0)
        finished.set()
        return f"late-{value}"

    blocking_tool.tool_info = {
        "tool_name": "blocking_tool",
        "tool_description": "blocking sync tool",
        "tool_params": [
            {
                "name": "value",
                "description": "v",
                "type": "string",
                "required": True,
            }
        ],
        "side_effect": "read_only",
    }

    def fast_tool(value):
        return {"ok": value}

    fast_tool.tool_info = {
        **blocking_tool.tool_info,
        "tool_name": "fast_tool",
    }
    return AsyncToolDispatcher(
        {"blocking_tool": blocking_tool, "fast_tool": fast_tool},
        {
            "blocking_tool": blocking_tool.tool_info,
            "fast_tool": fast_tool.tool_info,
        },
    )


def test_sync_entry_timeout_returns_promptly_and_next_call_not_blocked():
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    dispatcher = _blocking_tool_dispatcher(started, release, finished)

    async def timed_block():
        return await dispatcher.dispatch(
            "blocking_tool",
            {"value": "x"},
            session_id="sync-entry-timeout",
            timeout=0.08,
        )

    try:
        began = time.perf_counter()
        with pytest.raises(IdempotencyUnknownError):
            run_async_safely(timed_block())
        elapsed = time.perf_counter() - began
        assert elapsed < 0.5, (
            f"sync entry waited for the timed-out tool thread: {elapsed:.3f}s"
        )
        assert started.is_set()
        assert not finished.is_set()

        # The previous worker thread is still alive; a later sync entry call
        # uses its own loop/executor and is not delayed by it.
        async def fast_call():
            return await dispatcher.dispatch(
                "fast_tool",
                {"value": "ok"},
                session_id="sync-entry-fast",
            )

        second_began = time.perf_counter()
        result = run_async_safely(fast_call())
        second_elapsed = time.perf_counter() - second_began
        assert second_elapsed < 0.5
        assert result == '{"ok": "ok"}'
    finally:
        release.set()
    assert finished.wait(timeout=2.0)


def test_sync_entry_within_running_loop_also_returns_promptly_on_timeout():
    import asyncio

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    dispatcher = _blocking_tool_dispatcher(started, release, finished)

    async def inner_timed():
        return await dispatcher.dispatch(
            "blocking_tool",
            {"value": "y"},
            session_id="sync-entry-loop-timeout",
            timeout=0.08,
        )

    async def outer():
        began = time.perf_counter()
        with pytest.raises(IdempotencyUnknownError):
            run_async_safely(inner_timed())
        return time.perf_counter() - began

    try:
        elapsed = asyncio.run(outer())
        assert elapsed < 0.5, (
            f"sync entry inside running loop waited for tool thread: {elapsed:.3f}s"
        )
        assert started.is_set()
        assert not finished.is_set()
    finally:
        release.set()
    assert finished.wait(timeout=2.0)


# -- 4. 429 idempotency pollution + queued cancel removal --------------------


def test_store_delete_run_removes_row_events_and_idempotency_key(run_dir):
    store = SQLiteRunStore(run_dir / "delete.db")
    try:
        record, created = store.create_run(
            "payload", idempotency_key="del-key", owner="local-dev"
        )
        assert created is True
        assert store.list_events(record.id)

        assert store.delete_run(record.id) is True
        assert store.get_run(record.id) is None
        assert store.list_events(record.id) == []
        assert store.get_by_idempotency_key("del-key", owner="local-dev") is None

        replacement, created_again = store.create_run(
            "payload", idempotency_key="del-key", owner="local-dev"
        )
        assert created_again is True
        assert replacement.id != record.id

        # Only still-queued rows can be rolled back.
        assert store.claim_run(replacement.id, instance_id="i-1") is True
        assert store.delete_run(replacement.id) is False
        assert store.get_run(replacement.id) is not None
    finally:
        store.close()


def test_cancel_queued_removes_queue_item_and_frees_queue_slot(run_dir):
    runner = RecordingRunner()
    service = ExecutionService(
        run_dir / "cancel-queued.db",
        runner=runner,
        start=False,
        max_active_runs=5,
        max_queued_runs=1,
    )
    try:
        first = service.submit("first")
        assert service._queue.qsize() == 1

        cancelled = service.cancel(first.id, reason="drop me")
        assert cancelled is not None
        assert cancelled.status is RunStatus.cancelled
        assert service._queue.qsize() == 0

        second = service.submit("second")
        assert second.status is RunStatus.queued
        assert service._queue.qsize() == 1

        service.start()
        done = service.wait_for_terminal(second.id, timeout=3.0)
        assert done is not None and done.status is RunStatus.succeeded
        time.sleep(0.1)
        assert runner.calls == ["second"]
        assert service.get(first.id).status is RunStatus.cancelled
    finally:
        service.close()


def test_queue_full_429_rolls_back_record_and_same_key_retry_succeeds(run_dir):
    service = ExecutionService(
        run_dir / "queue-full.db",
        runner=RecordingRunner(),
        start=False,
        max_active_runs=5,
        max_queued_runs=1,
    )
    try:
        # Occupy the bounded in-memory queue while the store still has room,
        # forcing the put_nowait queue.Full backstop path.
        service._queue.put_nowait("__orphan__")
        with pytest.raises(RunLimitExceededError) as excinfo:
            service.submit(
                "payload", idempotency_key="retry-key", owner="local-dev"
            )
        assert excinfo.value.kind == "queued"
        # No record/event/key remains from the rejected submission.
        assert service.get_by_idempotency_key(
            "retry-key", owner="local-dev"
        ) is None
        assert service.list() == []

        assert service._queue.get_nowait() == "__orphan__"
        service._queue.task_done()

        record = service.submit(
            "payload", idempotency_key="retry-key", owner="local-dev"
        )
        assert record.status is RunStatus.queued
        assert record.idempotency_key == "retry-key"

        service.start()
        done = service.wait_for_terminal(record.id, timeout=3.0)
        assert done is not None
        assert done.status is RunStatus.succeeded
        assert done.result == {"echo": "payload"}
    finally:
        service.close()


def test_api_429_retry_with_same_idempotency_key_succeeds_after_cancel(
    run_dir, monkeypatch
):
    monkeypatch.setenv("AEGIS_MAX_ACTIVE_RUNS", "10")
    monkeypatch.setenv("AEGIS_MAX_QUEUED_RUNS", "1")
    from aegis_agent.service import create_app

    app = create_app(
        run_dir / "api-retry.db",
        runner=RecordingRunner(),
        start=False,
    )
    try:
        with _test_client(app) as client:
            first = client.post("/runs", json={"input": "one"})
            assert first.status_code == 202
            blocked = client.post(
                "/runs",
                json={"input": "two"},
                headers={"Idempotency-Key": "retry-1"},
            )
            assert blocked.status_code == 429
            assert "queued" in blocked.json()["detail"].lower()
            service = app.state.service
            assert service.get_by_idempotency_key(
                "retry-1", owner="local-dev"
            ) is None
            assert len(service.list(RunStatus.QUEUED)) == 1

            cancelled = client.post(f"/runs/{first.json()['id']}/cancel")
            assert cancelled.status_code == 200
            assert cancelled.json()["status"] == "cancelled"
            assert service._queue.qsize() == 0

            retried = client.post(
                "/runs",
                json={"input": "two"},
                headers={"Idempotency-Key": "retry-1"},
            )
            assert retried.status_code == 202
            body = retried.json()
            assert body["status"] == "queued"
            assert body["id"] != first.json()["id"]
            assert body["idempotency_key"] == "retry-1"

            service.start()
            done = service.wait_for_terminal(body["id"], timeout=3.0)
            assert done is not None
            assert done.status is RunStatus.succeeded
            assert done.result == {"echo": "two"}
    finally:
        if getattr(app.state, "service", None) is not None:
            app.state.service.close()
