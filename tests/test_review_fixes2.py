"""Regression tests for the second round of review fixes.

Covers:
1. Synchronous blocking tools run in a worker thread: timeout returns promptly
   without blocking the event loop, and the worker thread is not killed.
2. Owner-scoped idempotency keys: same owner/key + different input -> 409 API
   conflict; same owner/key + same input reuses; different owners are isolated.
3. Multi-instance heartbeat recovery: live heartbeats from another instance are
   not clobbered on startup; expired/own-instance running rows are recovered.
4. Atomic limit checks + bounded queue: concurrent submissions cannot exceed
   limits and a full queue returns 429 without accumulating runs.
5. AEGIS_REQUIRE_AUTH=1 refuses to create the app without tokens.

All runners/tools are local fakes; no network or model calls are made.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.service import (
    ExecutionService,
    IdempotencyConflictError,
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
    path = Path(tempfile.gettempdir()) / f"aegis-agent-review-fixes2-{uuid.uuid4().hex}"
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


def _test_client(app):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def _wait_status(service, run_id, status, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = service.get(run_id)
        if record is not None and record.status == status:
            return record
        time.sleep(0.01)
    raise AssertionError(f"run {run_id} did not reach {status}")


# -- 1. synchronous tool execution via run_in_executor ----------------------


def test_sync_blocking_tool_timeout_returns_promptly_and_keeps_loop_alive():
    calls = []
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocking_tool(value):
        calls.append(value)
        started.set()
        release.wait(timeout=1.0)
        finished.set()
        return f"late-{value}"

    blocking_tool.tool_info = {
        "tool_name": "blocking_tool",
        "tool_description": "blocking sync tool",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": True,
            }
        ],
        "side_effect": "read_only",
    }
    dispatcher = AsyncToolDispatcher(
        {"blocking_tool": blocking_tool},
        {"blocking_tool": blocking_tool.tool_info},
    )

    async def scenario():
        ticks = 0
        stop = asyncio.Event()

        async def heartbeat():
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        hb_task = asyncio.create_task(heartbeat())
        started_at = time.perf_counter()
        try:
            with pytest.raises(IdempotencyUnknownError):
                await dispatcher.dispatch(
                    "blocking_tool",
                    {"value": "x"},
                    session_id="sync-timeout",
                    timeout=0.08,
                )
            elapsed = time.perf_counter() - started_at
            ticks_during = ticks
            # Timeout cancelled only the wait; the worker thread is still alive
            # and may still complete its side effect.
            assert not finished.is_set()
        finally:
            release.set()
            stop.set()
            await hb_task
        deadline = time.monotonic() + 1.0
        while not finished.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        return elapsed, ticks_during

    elapsed, ticks_during = asyncio.run(scenario())
    assert elapsed < 0.5, f"blocking sync tool delayed timeout return: {elapsed}s"
    assert ticks_during >= 2, "event loop was blocked while sync tool ran"
    assert started.is_set()
    assert finished.wait(timeout=1.0), "worker thread did not continue after timeout"
    assert calls == ["x"]

    async def replay():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "blocking_tool", {"value": "x"}, session_id="sync-timeout"
            )

    asyncio.run(replay())
    assert calls == ["x"]


def test_sync_tool_result_and_exception_semantics_are_preserved():
    def add(value):
        return {"value": value}

    def boom(value):
        raise ValueError(f"bad:{value}")

    add.tool_info = {
        "tool_name": "add",
        "tool_description": "add",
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
    boom.tool_info = {**add.tool_info, "tool_name": "boom"}
    dispatcher = AsyncToolDispatcher(
        {"add": add, "boom": boom},
        {"add": add.tool_info, "boom": boom.tool_info},
    )

    async def scenario():
        ok = await dispatcher.dispatch("add", {"value": "ok"})
        failed = await dispatcher.dispatch("boom", {"value": "x"})
        return ok, failed

    ok, failed = asyncio.run(scenario())
    assert ok == '{"value": "ok"}'
    assert isinstance(failed, str)
    assert "ValueError" in failed
    assert "bad:x" not in failed


# -- 2. owner namespace + same-input conflict --------------------------------


def test_api_same_owner_key_different_input_returns_409(run_dir):
    from aegis_agent.service import create_app

    runner = RecordingRunner()
    app = create_app(run_dir / "runs.db", runner=runner, start=False)
    with _test_client(app) as client:
        first = client.post(
            "/runs",
            json={"input": {"a": 1, "b": 2}},
            headers={"Idempotency-Key": "key-1"},
        )
        assert first.status_code == 202
        run_id = first.json()["id"]

        # Same input (even with mapping key order changed) reuses the run.
        reused = client.post(
            "/runs",
            json={"input": {"b": 2, "a": 1}},
            headers={"Idempotency-Key": "key-1"},
        )
        assert reused.status_code == 202
        assert reused.json()["id"] == run_id

        different = client.post(
            "/runs",
            json={"input": {"a": 2}},
            headers={"Idempotency-Key": "key-1"},
        )
        assert different.status_code == 409
        assert "different input" in different.json()["detail"].lower()
        assert len(app.state.service.list(RunStatus.QUEUED)) == 1


def test_different_owner_same_key_is_isolated(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1,bob:tok2")
    from aegis_agent.service import create_app

    runner = RecordingRunner()
    alice = {"Authorization": "Bearer tok1"}
    bob = {"Authorization": "Bearer tok2"}
    app = create_app(run_dir / "runs.db", runner=runner, start=False)
    with _test_client(app) as client:
        created_a = client.post(
            "/runs",
            json={"input": "alpha"},
            headers={**alice, "Idempotency-Key": "shared"},
        )
        assert created_a.status_code == 202
        run_a = created_a.json()["id"]

        # Bob reuses the same key with different input: isolated namespace, no
        # conflict with alice and no visibility of alice's run.
        created_b = client.post(
            "/runs",
            json={"input": "beta"},
            headers={**bob, "Idempotency-Key": "shared"},
        )
        assert created_b.status_code == 202
        run_b = created_b.json()["id"]
        assert run_b != run_a
        assert app.state.service.get(run_b).owner == "bob"
        assert client.get(f"/runs/{run_a}", headers=bob).status_code == 404
        assert client.get(f"/runs/{run_b}", headers=alice).status_code == 404

        # Each owner reuses its own run for same input, conflicts on changed input.
        assert (
            client.post(
                "/runs",
                json={"input": "alpha"},
                headers={**alice, "Idempotency-Key": "shared"},
            ).json()["id"]
            == run_a
        )
        assert (
            client.post(
                "/runs",
                json={"input": "beta"},
                headers={**bob, "Idempotency-Key": "shared"},
            ).json()["id"]
            == run_b
        )
        assert (
            client.post(
                "/runs",
                json={"input": "alpha-changed"},
                headers={**alice, "Idempotency-Key": "shared"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/runs",
                json={"input": "beta-changed"},
                headers={**bob, "Idempotency-Key": "shared"},
            ).status_code
            == 409
        )


def test_store_legacy_schema_migrates_owner_namespace_and_heartbeat_columns(run_dir):
    db_path = run_dir / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE runs (
            id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE,
            status TEXT NOT NULL,
            input TEXT NOT NULL,
            result TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            owner TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO runs
            (id, idempotency_key, status, input, result, error,
             created_at, updated_at, started_at, finished_at, owner)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "run_old",
            "legacy-key",
            "succeeded",
            '"one"',
            '{"ok":true}',
            None,
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T00:00:00+00:00",
            "2024-01-01T00:00:01+00:00",
            "alice",
        ),
    )
    conn.commit()
    conn.close()

    store = SQLiteRunStore(db_path)
    try:
        columns = {
            row["name"]
            for row in store._conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        assert {"owner", "instance_id", "heartbeat_at"} <= columns
        old = store.get_run("run_old")
        assert old is not None and old.owner == "alice"

        # The legacy single-column unique constraint was removed: another owner
        # can use the same key, while alice still reuses/conflicts correctly.
        bob_run, bob_created = store.create_run(
            "one", idempotency_key="legacy-key", owner="bob"
        )
        assert bob_created is True
        assert bob_run.id != "run_old"
        alice_run, alice_created = store.create_run(
            "one", idempotency_key="legacy-key", owner="alice"
        )
        assert alice_created is False
        assert alice_run.id == "run_old"
        with pytest.raises(IdempotencyConflictError):
            store.create_run("two", idempotency_key="legacy-key", owner="alice")
    finally:
        store.close()


# -- 3. multi-instance heartbeat recovery -----------------------------------


def test_startup_reconcile_spares_live_other_instance_and_recovers_expired(run_dir):
    db_path = run_dir / "multi.db"
    seed = SQLiteRunStore(db_path)
    created, _ = seed.create_run("job", idempotency_key="multi-1")
    assert seed.claim_run(created.id, instance_id="instance-A") is True
    seed.close()

    # Fresh heartbeat owned by another live instance is left running.
    service_b = ExecutionService(
        db_path,
        runner=RecordingRunner(),
        instance_id="instance-B",
        heartbeat_ttl=5.0,
        start=False,
    )
    try:
        assert service_b.reconciled == []
        current = service_b.get(created.id)
        assert current is not None
        assert current.status is RunStatus.running
        assert current.instance_id == "instance-A"
        assert current.heartbeat_at
    finally:
        service_b.close()

    # Expired heartbeat is recovered to unknown (never replayed).
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET heartbeat_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", created.id),
        )
        conn.commit()
    service_c = ExecutionService(
        db_path,
        runner=RecordingRunner(),
        instance_id="instance-C",
        heartbeat_ttl=5.0,
        start=False,
    )
    try:
        recovered = service_c.get(created.id)
        assert recovered is not None
        assert recovered.status is RunStatus.unknown
        assert "restart" in (recovered.error or "").lower()
        assert [record.id for record in service_c.reconciled] == [created.id]
    finally:
        service_c.close()


def test_startup_reconcile_recovers_same_instance_leftover_even_if_fresh(run_dir):
    db_path = run_dir / "same-instance.db"
    seed = SQLiteRunStore(db_path)
    created, _ = seed.create_run("job", idempotency_key="same-1")
    assert seed.claim_run(created.id, instance_id="instance-X") is True
    seed.close()

    restarted = ExecutionService(
        db_path,
        runner=RecordingRunner(),
        instance_id="instance-X",
        heartbeat_ttl=300.0,
        start=False,
    )
    try:
        record = restarted.get(created.id)
        assert record is not None
        assert record.status is RunStatus.unknown
        assert [item.id for item in restarted.reconciled] == [created.id]
    finally:
        restarted.close()


def test_periodic_heartbeat_prevents_other_instance_recovery(run_dir):
    db_path = run_dir / "live-heartbeat.db"
    runner = BlockingRunner()
    service_a = ExecutionService(
        db_path,
        runner=runner,
        instance_id="instance-A",
        heartbeat_ttl=0.2,
        max_workers=1,
    )
    service_b = None
    try:
        submitted = service_a.submit("long-job")
        assert runner.started.wait(timeout=3.0)
        running = _wait_status(service_a, submitted.id, RunStatus.running)
        first_heartbeat = running.heartbeat_at
        assert first_heartbeat

        # Wait longer than the recovery threshold; the heartbeat thread must
        # refresh heartbeat_at while the runner is still executing.
        time.sleep(0.5)
        refreshed = service_a.get(submitted.id)
        assert refreshed is not None
        assert refreshed.heartbeat_at
        assert refreshed.heartbeat_at != first_heartbeat

        service_b = ExecutionService(
            db_path,
            runner=RecordingRunner(),
            instance_id="instance-B",
            heartbeat_ttl=0.2,
            start=False,
        )
        assert service_b.reconciled == []
        still_running = service_b.get(submitted.id)
        assert still_running is not None
        assert still_running.status is RunStatus.running
        runner.release.set()
        _wait_status(service_a, submitted.id, RunStatus.succeeded)
    finally:
        if service_b is not None:
            service_b.close()
        runner.release.set()
        service_a.close()

    final = SQLiteRunStore(db_path)
    try:
        done = final.get_run(submitted.id)
        assert done is not None
        assert done.status is RunStatus.succeeded
    finally:
        final.close()


# -- 4. atomic limits + bounded queue ---------------------------------------


def test_concurrent_submissions_cannot_exceed_queued_limit(run_dir):
    runner = RecordingRunner()
    service = ExecutionService(
        run_dir / "limits.db",
        runner=runner,
        start=False,
        max_active_runs=5,
        max_queued_runs=2,
    )
    try:
        assert service._queue.maxsize == 2
        workers = 8
        barrier = threading.Barrier(workers)
        successes = []
        failures = []
        lock = threading.Lock()

        def submitter(index):
            barrier.wait(timeout=5.0)
            try:
                record = service.submit(f"input-{index}")
            except RunLimitExceededError as exc:
                with lock:
                    failures.append(exc)
            else:
                with lock:
                    successes.append(record)

        threads = [
            threading.Thread(target=submitter, args=(index,))
            for index in range(workers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
            assert not thread.is_alive(), "submitter thread did not finish"

        assert len(successes) == 2
        assert len(failures) == 6
        assert all(exc.kind == "queued" for exc in failures)
        queued = service.list(RunStatus.QUEUED)
        assert len(queued) == 2
        assert service._queue.qsize() == 2

        # The bounded queue rejects further submissions instead of hanging or
        # accumulating runs.
        with pytest.raises(RunLimitExceededError) as excinfo:
            service.submit("overflow")
        assert excinfo.value.kind == "queued"
        assert len(service.list(RunStatus.QUEUED)) == 2
    finally:
        service.close()


def test_api_queue_limit_returns_429_without_backlog(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_MAX_ACTIVE_RUNS", "10")
    monkeypatch.setenv("AEGIS_MAX_QUEUED_RUNS", "1")
    from aegis_agent.service import create_app

    app = create_app(
        run_dir / "api-limits.db",
        runner=RecordingRunner(),
        start=False,
    )
    try:
        assert app.state.service._queue.maxsize == 1
        with _test_client(app) as client:
            first = client.post("/runs", json={"input": "one"})
            assert first.status_code == 202
            blocked = client.post("/runs", json={"input": "two"})
            assert blocked.status_code == 429
            assert "queued" in blocked.json()["detail"].lower()
            assert len(app.state.service.list(RunStatus.QUEUED)) == 1
    finally:
        if getattr(app.state, "service", None) is not None:
            app.state.service.close()


# -- 5. AEGIS_REQUIRE_AUTH=1 -------------------------------------------


def test_require_auth_without_token_refuses_to_create_app(run_dir, monkeypatch):
    from aegis_agent.service import create_app

    monkeypatch.setenv("AEGIS_REQUIRE_AUTH", "1")
    with pytest.raises(RuntimeError) as excinfo:
        create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    assert "AEGIS_REQUIRE_AUTH" in str(excinfo.value)

    # With a token configured the app starts in token-auth mode.
    monkeypatch.setenv("AEGIS_SERVICE_TOKEN", "secret-token")
    app = create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    try:
        assert app.state.auth_mode == "token"
        with _test_client(app) as client:
            assert client.post("/runs", json={"input": "x"}).status_code == 401
            created = client.post(
                "/runs",
                json={"input": "x"},
                headers={"Authorization": "Bearer secret-token"},
            )
            assert created.status_code == 202
    finally:
        app.state.service.close()