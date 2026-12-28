"""Auth, ownership and limit tests for the AegisAgent HTTP service."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from aegis_agent.service.models import RunStatus

ENV_KEYS = (
    "AEGIS_SERVICE_TOKENS",
    "AEGIS_SERVICE_TOKEN",
    "AEGIS_SERVICE_SUBJECT",
    "AEGIS_MAX_ACTIVE_RUNS",
    "AEGIS_MAX_QUEUED_RUNS",
    "AEGIS_MAX_SSE_CONNECTIONS",
)


class RecordingRunner:
    def __init__(self):
        self.inputs = []

    def __call__(self, input_value, cancellation_token):
        self.inputs.append(input_value)
        return f"done:{input_value}"


class BlockingRunner:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, input_value, cancellation_token):
        self.started.set()
        self.release.wait(timeout=30.0)
        return f"done:{input_value}"


def _test_client(app):
    pytest.importorskip("fastapi")
    from tests._streaming_testclient import StreamingTestClient

    return StreamingTestClient(app)


def _make_app(tmp_path, runner, **kwargs):
    from aegis_agent.service import create_app

    return create_app(tmp_path / "runs.db", runner=runner, **kwargs)


def _wait_status(service, run_id, status, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = service.get(run_id)
        if record is not None and record.status == status:
            return record
        time.sleep(0.01)
    raise AssertionError(f"run {run_id} did not reach {status}")


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-service-auth-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_service_env(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def test_runs_require_bearer_token(run_dir, monkeypatch):
    monkeypatch.setenv(
        "AEGIS_SERVICE_TOKENS",
        "alice:tok1,bob:to:k2",
    )
    app = _make_app(run_dir, RecordingRunner())
    with _test_client(app) as client:
        for method, path, kwargs in (
            ("post", "/runs", {"json": {"input": "x"}}),
            ("get", "/runs/run_missing", {}),
            ("post", "/runs/run_missing/cancel", {}),
            ("get", "/runs/run_missing/events", {}),
            ("post", "/runs/run_missing/approvals/ap1", {"json": {"decision": "approve"}}),
        ):
            no_token = getattr(client, method)(path, **kwargs)
            assert no_token.status_code == 401, (method, path, no_token.text)
            assert no_token.headers["X-Auth-Mode"] == "token"
            wrong = getattr(client, method)(
                path, headers={"Authorization": "Bearer wrong-token"}, **kwargs
            )
            assert wrong.status_code == 401, (method, path, wrong.text)
            assert wrong.headers["X-Auth-Mode"] == "token"

        created = client.post(
            "/runs",
            json={"input": "hello"},
            headers={"Authorization": "Bearer tok1"},
        )
        assert created.status_code == 202
        assert created.headers["X-Auth-Mode"] == "token"
        run_id = created.json()["id"]
        assert app.state.service.get(run_id).owner == "alice"
        queried = client.get(
            f"/runs/{run_id}", headers={"Authorization": "Bearer tok1"}
        )
        assert queried.status_code == 200
        assert queried.headers["X-Auth-Mode"] == "token"
        # Token containing a colon still authenticates as bob.
        other = client.get(
            f"/runs/{run_id}", headers={"Authorization": "Bearer to:k2"}
        )
        assert other.status_code == 404


def test_single_token_compat_and_default_subject(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKEN", "solo-token")
    app = _make_app(run_dir, RecordingRunner())
    with _test_client(app) as client:
        created = client.post(
            "/runs",
            json={"input": "hello"},
            headers={"Authorization": "Bearer solo-token"},
        )
        assert created.status_code == 202
        assert created.headers["X-Auth-Mode"] == "token"
        assert app.state.service.get(created.json()["id"]).owner == "default"


def test_dev_mode_allows_requests_and_sets_header(run_dir):
    app = _make_app(run_dir, RecordingRunner())
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "hello"})
        assert created.status_code == 202
        assert created.headers["X-Auth-Mode"] == "dev"
        run_id = created.json()["id"]
        assert app.state.service.get(run_id).owner == "local-dev"
        queried = client.get(f"/runs/{run_id}")
        assert queried.status_code == 200
        assert queried.headers["X-Auth-Mode"] == "dev"
        missing = client.get("/runs/run_missing")
        assert missing.status_code == 404
        assert missing.headers["X-Auth-Mode"] == "dev"


def test_other_users_run_is_404_everywhere(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1,bob:tok2")
    alice = {"Authorization": "Bearer tok1"}
    bob = {"Authorization": "Bearer tok2"}
    app = _make_app(run_dir, RecordingRunner())
    with _test_client(app) as client:
        created = client.post(
            "/runs",
            json={"input": "secret"},
            headers={**alice, "Idempotency-Key": "shared-key"},
        )
        assert created.status_code == 202
        run_id = created.json()["id"]
        assert client.get(f"/runs/{run_id}", headers=bob).status_code == 404
        assert client.get(f"/runs/{run_id}/events", headers=bob).status_code == 404
        assert client.post(f"/runs/{run_id}/cancel", headers=bob).status_code == 404
        approval = client.post(
            f"/runs/{run_id}/approvals/ap1",
            json={"decision": "approve"},
            headers=bob,
        )
        assert approval.status_code == 404
        # Idempotency keys are owner-scoped: bob's reuse of the same key and
        # input creates bob's own run and never references or leaks alice's.
        replay = client.post(
            "/runs",
            json={"input": "secret"},
            headers={**bob, "Idempotency-Key": "shared-key"},
        )
        assert replay.status_code == 202
        assert replay.json()["id"] != run_id
        assert app.state.service.get(replay.json()["id"]).owner == "bob"
        assert client.get(f"/runs/{run_id}", headers=bob).status_code == 404
        assert client.get(f"/runs/{run_id}", headers=alice).status_code == 200
        # Bob's replay with the same input reuses bob's own run.
        bob_again = client.post(
            "/runs",
            json={"input": "secret"},
            headers={**bob, "Idempotency-Key": "shared-key"},
        )
        assert bob_again.status_code == 202
        assert bob_again.json()["id"] == replay.json()["id"]
        # Different input under bob's own key conflicts without touching alice.
        bob_conflict = client.post(
            "/runs",
            json={"input": "bob-different"},
            headers={**bob, "Idempotency-Key": "shared-key"},
        )
        assert bob_conflict.status_code == 409


def test_active_run_limit_returns_429(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1")
    monkeypatch.setenv("AEGIS_MAX_ACTIVE_RUNS", "1")
    monkeypatch.setenv("AEGIS_MAX_QUEUED_RUNS", "10")
    runner = BlockingRunner()
    headers = {"Authorization": "Bearer tok1"}
    app = _make_app(run_dir, runner, max_workers=1)
    with _test_client(app) as client:
        try:
            first = client.post("/runs", json={"input": "1"}, headers=headers)
            assert first.status_code == 202
            _wait_status(app.state.service, first.json()["id"], RunStatus.RUNNING)
            assert runner.started.wait(timeout=10.0)
            blocked = client.post("/runs", json={"input": "2"}, headers=headers)
            assert blocked.status_code == 429
            assert blocked.headers["X-Auth-Mode"] == "token"
            assert "active" in blocked.json()["detail"].lower()
        finally:
            runner.release.set()


def test_queued_run_limit_returns_429(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1")
    monkeypatch.setenv("AEGIS_MAX_ACTIVE_RUNS", "10")
    monkeypatch.setenv("AEGIS_MAX_QUEUED_RUNS", "1")
    runner = BlockingRunner()
    headers = {"Authorization": "Bearer tok1"}
    app = _make_app(run_dir, runner, max_workers=1)
    with _test_client(app) as client:
        try:
            first = client.post("/runs", json={"input": "1"}, headers=headers)
            assert first.status_code == 202
            _wait_status(app.state.service, first.json()["id"], RunStatus.RUNNING)
            assert runner.started.wait(timeout=10.0)
            second = client.post("/runs", json={"input": "2"}, headers=headers)
            assert second.status_code == 202
            assert app.state.service.get(second.json()["id"]).status is RunStatus.QUEUED
            blocked = client.post("/runs", json={"input": "3"}, headers=headers)
            assert blocked.status_code == 429
            assert "queued" in blocked.json()["detail"].lower()
        finally:
            runner.release.set()


def test_sse_connection_limit_and_release(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1")
    monkeypatch.setenv("AEGIS_MAX_SSE_CONNECTIONS", "1")
    runner = BlockingRunner()
    headers = {"Authorization": "Bearer tok1"}
    app = _make_app(
        run_dir,
        runner,
        max_workers=1,
        heartbeat_interval=5.0,
        poll_interval=0.01,
    )
    with _test_client(app) as client:
        try:
            created = client.post("/runs", json={"input": "1"}, headers=headers)
            assert created.status_code == 202
            run_id = created.json()["id"]
            _wait_status(app.state.service, run_id, RunStatus.RUNNING)
            assert runner.started.wait(timeout=10.0)
            with client.stream(
                "GET", f"/runs/{run_id}/events", headers=headers
            ) as first:
                assert first.status_code == 200
                blocked = client.get(f"/runs/{run_id}/events", headers=headers)
                assert blocked.status_code == 429
                assert blocked.headers["X-Auth-Mode"] == "token"
                assert "sse" in blocked.json()["detail"].lower()
            # Closing the first stream releases its slot.
            reopened = False
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                with client.stream(
                    "GET", f"/runs/{run_id}/events", headers=headers
                ) as again:
                    if again.status_code == 200:
                        reopened = True
                        break
                    assert again.status_code == 429
                time.sleep(0.02)
            assert reopened, "SSE slot was not released after closing the stream"
        finally:
            runner.release.set()