"""Service run lifecycle tests: idempotency, query, cancel, reconciliation, 404.

Runners are fakes: no real model/network call is ever made.  Core store/service
tests run even when the optional FastAPI dependency is absent; API tests import
``fastapi`` lazily via ``pytest.importorskip`` / TestClient helper.
"""

from __future__ import annotations

import os
import shutil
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
    """Per-test temp directory created with default permissions.

    pytest's built-in ``tmp_path`` creates directories with mode 0o700, which
    on some Windows Python builds produces an ACL that blocks the current user
    from creating children; default-mode ``makedirs`` works everywhere here.
    """

    path = Path(tempfile.gettempdir()) / f"aegis-agent-service-test-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class RecordingRunner:
    """Instant fake runner recording every invocation."""

    def __init__(self) -> None:
        self.calls: list[object] = []
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls.append(input_value)
        return {"echo": input_value}


class FailingRunner:
    def __call__(self, input_value, cancellation_token):
        raise RuntimeError("boom")


class CooperativeBlockingRunner:
    """Blocks until its cancellation token is cancelled, then raises."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls += 1
        self.started.set()
        while not cancellation_token.cancelled and not self.release.is_set():
            time.sleep(0.005)
        if cancellation_token.cancelled:
            raise RunCancelled(cancellation_token.reason or "cancelled")
        return f"done:{input_value}"


def _test_client(app):
    """Create a TestClient, skipping only the API test if fastapi is absent."""

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def _wait_for(service: ExecutionService, run_id: str, status: RunStatus, timeout: float = 3.0):
    record = service.wait_for_terminal(run_id, timeout=timeout)
    assert record is not None
    assert record.status == status, f"expected {status}, got {record.status} ({record.error})"
    return record


def test_api_create_idempotent_and_query_run(run_dir):
    runner = RecordingRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner)
    with _test_client(app) as client:
        first = client.post(
            "/runs",
            json={"input": "hello"},
            headers={"Idempotency-Key": "key-1"},
        )
        assert first.status_code == 202
        first_body = first.json()
        assert first_body["status"] == "queued"
        assert first_body["idempotency_key"] == "key-1"
        assert first.headers["location"] == f"/runs/{first_body['id']}"

        # Same header key with the same input reuses the same run.
        duplicate = client.post(
            "/runs",
            json={"input": "hello"},
            headers={"Idempotency-Key": "key-1"},
        )
        assert duplicate.status_code == 202
        assert duplicate.json()["id"] == first_body["id"]

        # Same owner/key with a different input conflicts with 409.
        conflict = client.post(
            "/runs",
            json={"input": "different-input"},
            headers={"Idempotency-Key": "key-1"},
        )
        assert conflict.status_code == 409
        assert "different input" in conflict.json()["detail"].lower()

        # Body idempotency key works as an alternative to the header.
        body_one = client.post("/runs", json={"input": "payload", "idempotency_key": "body-key"})
        body_two = client.post("/runs", json={"input": "payload", "idempotency_key": "body-key"})
        assert body_one.status_code == 202
        assert body_two.status_code == 202
        assert body_one.json()["id"] == body_two.json()["id"]

        service = app.state.service
        _wait_for(service, first_body["id"], RunStatus.succeeded)
        _wait_for(service, body_one.json()["id"], RunStatus.succeeded)

        got = client.get(f"/runs/{first_body['id']}")
        assert got.status_code == 200
        body = got.json()
        assert body["id"] == first_body["id"]
        assert body["status"] == "succeeded"
        assert body["input"] == "hello"
        assert body["result"] == {"echo": "hello"}
        assert body["error"] is None
        assert body["created_at"] and body["updated_at"]
        assert body["started_at"] and body["finished_at"]

        assert runner.calls == ["hello", "payload"]


def test_api_unknown_run_returns_404(run_dir):
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=RecordingRunner())
    with _test_client(app) as client:
        assert client.get("/runs/does-not-exist").status_code == 404
        assert client.post("/runs/does-not-exist/cancel").status_code == 404


def test_api_cancel_queued_run_never_executes(run_dir):
    runner = RecordingRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner, start=False)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "queued"}, headers={"Idempotency-Key": "q-1"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        assert created.json()["status"] == "queued"

        cancelled = client.post(f"/runs/{run_id}/cancel")
        assert cancelled.status_code == 200
        body = cancelled.json()
        assert body["status"] == "cancelled"
        assert body["finished_at"] is not None
        assert body["error"]

        # Starting workers after cancellation must not peek/execute the run.
        app.state.service.start()
        time.sleep(0.2)
        assert runner.calls == []
        assert client.get(f"/runs/{run_id}").json()["status"] == "cancelled"


def test_api_cancel_running_run_is_cooperative(run_dir):
    runner = CooperativeBlockingRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner, cancel_wait=1.0)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "long-running"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        assert runner.started.wait(2.0)
        assert client.get(f"/runs/{run_id}").json()["status"] == "running"

        cancelled = client.post(f"/runs/{run_id}/cancel")
        assert cancelled.status_code == 200
        body = cancelled.json()
        assert body["status"] == "cancelled"
        assert "cancel" in body["error"].lower()
        assert runner.calls == 1
        assert client.get(f"/runs/{run_id}").json()["status"] == "cancelled"

        # Cancelling again is harmless and keeps the cancelled terminal state.
        again = client.post(f"/runs/{run_id}/cancel")
        assert again.status_code == 200
        assert again.json()["status"] == "cancelled"


def test_failed_run_records_error(run_dir):
    service = ExecutionService(run_dir / "runs.db", runner=FailingRunner())
    try:
        created = service.submit("bad-input")
        done = _wait_for(service, created.id, RunStatus.failed, timeout=2.0)
        assert done.error == "RuntimeError: execution failed"
        assert "boom" not in (done.error or "")
        assert done.result is None
        assert done.finished_at is not None
    finally:
        service.close()


def test_restart_reconciles_running_to_unknown_without_replay(run_dir):
    db_path = run_dir / "runs.db"
    seed = SQLiteRunStore(db_path)
    interrupted, created = seed.create_run("was-running", idempotency_key="crash-key")
    assert created is True
    assert seed.claim_run(interrupted.id) is True
    queued, created = seed.create_run("never-started", idempotency_key="queued-key")
    assert created is True
    seed.close()

    runner = RecordingRunner()
    service = ExecutionService(db_path, runner=runner)
    try:
        unknown = service.get(interrupted.id)
        assert unknown is not None
        assert unknown.status == RunStatus.unknown
        assert "restart" in (unknown.error or "").lower()
        assert "replay" in (unknown.error or "").lower()
        assert unknown.finished_at is not None

        # Queued work never began and is resumed safely.
        resumed = _wait_for(service, queued.id, RunStatus.succeeded, timeout=2.0)
        assert resumed.result == {"echo": "never-started"}

        # Same idempotency key after restart returns the unknown run; no replay.
        again = service.submit("was-running", idempotency_key="crash-key")
        assert again.id == interrupted.id
        assert again.status == RunStatus.unknown
        time.sleep(0.15)
        assert runner.calls == ["never-started"]
    finally:
        service.close()


def test_api_reports_unknown_after_restart_reconciliation(run_dir):
    db_path = run_dir / "runs.db"
    seed = SQLiteRunStore(db_path)
    interrupted, _ = seed.create_run(
        "crashed", idempotency_key="api-crash", owner="local-dev"
    )
    assert seed.claim_run(interrupted.id) is True
    seed.close()

    runner = RecordingRunner()
    from aegis_agent.service import create_app

    app = create_app(db_path, runner=runner)
    with _test_client(app) as client:
        got = client.get(f"/runs/{interrupted.id}")
        assert got.status_code == 200
        assert got.json()["status"] == "unknown"

        duplicate = client.post(
            "/runs",
            json={"input": "crashed"},
            headers={"Idempotency-Key": "api-crash"},
        )
        assert duplicate.status_code == 202
        assert duplicate.json()["id"] == interrupted.id
        assert duplicate.json()["status"] == "unknown"
        assert runner.calls == []
