"""Regression tests for R3 review fixes.

1. Sync-entry tool work uses one bounded, shared executor.
2. Sync entry still returns promptly when a blocking tool times out.
3. HTTP approval actor comes from the authenticated subject, never the body.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from aegis_agent import core
from aegis_agent.core import _get_sync_tool_executor, run_async_safely


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-review-r3-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _test_client(app):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def test_sync_tool_executor_is_shared_and_bounded(monkeypatch):
    fresh = core._SYNC_TOOL_EXECUTOR is None
    monkeypatch.setenv("AEGIS_SYNC_TOOL_WORKERS", "2")
    executor = _get_sync_tool_executor()
    assert executor is _get_sync_tool_executor()
    if fresh:
        assert executor._max_workers == 2
    max_workers = executor._max_workers
    assert 1 <= max_workers <= 64

    release = threading.Event()
    lock = threading.Lock()
    enough_started = threading.Event()
    started_count = 0

    def blocker():
        nonlocal started_count
        with lock:
            started_count += 1
            if started_count >= max_workers:
                enough_started.set()
        release.wait(timeout=10.0)
        return "done"

    futures = [executor.submit(blocker) for _ in range(max_workers + 4)]
    try:
        assert enough_started.wait(timeout=5.0), (
            "bounded executor workers did not start"
        )
        live = [
            thread
            for thread in threading.enumerate()
            if thread.name.startswith("aegis-agent-sync-tool")
        ]
        assert len(live) <= max_workers
        # Only max_workers tasks can run; the extra four queue in the executor.
        with lock:
            assert started_count == max_workers
    finally:
        release.set()
    results = [future.result(timeout=5.0) for future in futures]
    assert results == ["done"] * len(futures)


def test_sync_entry_returns_promptly_on_tool_timeout():
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocking_tool():
        started.set()
        try:
            release.wait(timeout=10.0)
        finally:
            finished.set()
        return "released"

    async def timed_block():
        loop = asyncio.get_running_loop()
        await asyncio.wait_for(
            loop.run_in_executor(None, blocking_tool), timeout=0.1
        )

    try:
        began = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            run_async_safely(timed_block())
        elapsed = time.monotonic() - began
        assert elapsed < 5.0
        assert started.is_set()
        assert not finished.is_set()
    finally:
        release.set()
    assert finished.wait(timeout=2.0)


class _EchoRunner:
    def __call__(self, input_value, cancellation_token):
        return f"done:{input_value}"


def test_http_approval_actor_is_authenticated_subject(run_dir, monkeypatch):
    from aegis_agent.service import create_app

    monkeypatch.delenv("AEGIS_SERVICE_TOKEN", raising=False)
    monkeypatch.delenv("AEGIS_SERVICE_SUBJECT", raising=False)
    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok-alice,bob:tok-bob")
    headers = {"Authorization": "Bearer tok-alice"}

    app = create_app(run_dir / "runs.db", runner=_EchoRunner(), start=False)
    with _test_client(app) as client:
        created = client.post(
            "/runs", json={"input": "spoof"}, headers=headers
        )
        assert created.status_code == 202
        run_id = created.json()["id"]
        service = app.state.service
        assert service.get(run_id).owner == "alice"
        record = service.create_approval(
            run_id,
            "aid-spoof",
            operation="tool.write",
            arguments={"path": "report.txt"},
        )
        assert record is not None
        assert record.status == "pending"

        response = client.post(
            f"/runs/{run_id}/approvals/aid-spoof",
            json={"decision": "approve", "reason": "ok", "actor": "Bob"},
            headers=headers,
        )
        assert response.status_code == 200
        body = response.json()
        assert body["actor"] == "alice"
        assert body["actor"] != "Bob"
        assert body["claimed_actor"] == "Bob"
        stored = service.get_approval(run_id, "aid-spoof")
        assert stored is not None
        assert stored.status == "approved"
        assert stored.result["actor"] == "alice"
        assert stored.result["claimed_actor"] == "Bob"