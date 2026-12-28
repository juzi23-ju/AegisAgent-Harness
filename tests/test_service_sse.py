"""Service SSE event stream and approval endpoint tests.

Covers durable event replay, Last-Event-ID / ``after`` resume, heartbeat
cursor neutrality, bounded-buffer cursor expiry (410), terminal replay, H3
ApprovalService token issuance, idempotent approval decisions, 409 conflicts
and 404 unknown run/approval responses.  Runners are fakes; no network/model
calls are made.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import pytest

from aegis_agent.security import ApprovalToken, SecurityContext
from aegis_agent.service import (
    ExecutionService,
    RunStatus,
    SQLiteRunStore,
)


@pytest.fixture
def run_dir():
    """Per-test temp directory created with default permissions."""

    path = Path(tempfile.gettempdir()) / f"aegis-agent-service-sse-test-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class RecordingRunner:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls.append(input_value)
        return {"echo": input_value}


class GatedRunner:
    """Starts only when released, so SSE tests can disconnect mid-run."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, input_value, cancellation_token):
        with self._lock:
            self.calls += 1
        self.started.set()
        self.release.wait(timeout=5.0)
        return {"echo": input_value}


def _test_client(app):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def _wait_for(service: ExecutionService, run_id: str, status: RunStatus, timeout: float = 3.0):
    record = service.wait_for_terminal(run_id, timeout=timeout)
    assert record is not None
    assert record.status == status, f"expected {status}, got {record.status} ({record.error})"
    return record


def _iter_sse(response):
    """Parse an SSE response body into frame dictionaries.

    Comment frames look like ``{"comment": "heartbeat"}``; event frames have
    ``id``, ``event`` and decoded JSON ``data``.
    """

    frame: dict = {}
    data_lines: list[str] = []
    for raw_line in response.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if line == "":
            if frame or data_lines:
                if data_lines:
                    frame["data"] = json.loads("\n".join(data_lines))
                yield frame
            frame = {}
            data_lines = []
            continue
        if line.startswith(":"):
            frame["comment"] = line[1:].strip()
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data_lines.append(value)
            else:
                frame[field] = value


def test_sse_disconnect_resume_with_last_event_id_and_after(run_dir):
    runner = GatedRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner, heartbeat_interval=0.05, poll_interval=0.01)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "resume"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        assert runner.started.wait(2.0)

        received: list[dict] = []
        try:
            with client.stream("GET", f"/runs/{run_id}/events") as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
                for frame in _iter_sse(response):
                    if "comment" in frame:
                        continue
                    received.append(frame)
                    if frame.get("event") == "run.running":
                        break
        finally:
            runner.release.set()

        assert [frame["event"] for frame in received] == ["run.queued", "run.running"]
        running_id = int(received[-1]["id"])
        assert running_id == 2

        # Disconnected before terminal: the runner finishes offline, then the
        # client resumes from the last id it actually received.
        service = app.state.service
        _wait_for(service, run_id, RunStatus.succeeded)

        with client.stream(
                "GET",
                f"/runs/{run_id}/events",
                headers={"Last-Event-ID": str(running_id)},
        ) as resumed_response:
            assert resumed_response.status_code == 200
            resumed = [f for f in _iter_sse(resumed_response) if "comment" not in f]
        assert [frame["event"] for frame in resumed] == ["run.succeeded"]
        assert int(resumed[0]["id"]) == running_id + 1
        assert resumed[0]["data"]["status"] == "succeeded"
        assert resumed[0]["data"]["result"] == {"echo": "resume"}

        # ``after`` replay is at-least-once: already delivered seq 2 is sent
        # again (client dedups by seq); no event is lost.
        with client.stream("GET", f"/runs/{run_id}/events?after=1") as replay_response:
            assert replay_response.status_code == 200
            replay = [f for f in _iter_sse(replay_response) if "comment" not in f]
        assert [int(frame["id"]) for frame in replay] == [2, 3]
        assert [frame["event"] for frame in replay] == ["run.running", "run.succeeded"]


def test_sse_terminal_event_is_replayable(run_dir):
    runner = RecordingRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "terminal"})
        run_id = created.json()["id"]
        _wait_for(app.state.service, run_id, RunStatus.succeeded)

        first = client.get(f"/runs/{run_id}/events")
        assert first.status_code == 200
        assert first.headers["content-type"].startswith("text/event-stream")
        frames = list(_iter_sse(first))
        assert [frame["event"] for frame in frames] == [
            "run.queued",
            "run.running",
            "run.succeeded",
        ]
        assert [int(frame["id"]) for frame in frames] == [1, 2, 3]
        terminal = frames[-1]
        assert terminal["data"]["status"] == "succeeded"
        assert terminal["data"]["payload"]["status"] == "succeeded"
        assert terminal["data"]["result"] == {"echo": "terminal"}

        # Replaying from before the terminal event yields it again.
        with client.stream(
                "GET",
                f"/runs/{run_id}/events",
                headers={"Last-Event-ID": "2"},
        ) as replay_response:
            assert replay_response.status_code == 200
            replay = list(_iter_sse(replay_response))
        assert [frame["event"] for frame in replay] == ["run.succeeded"]
        assert replay[0]["id"] == "3"
        assert replay[0]["data"]["status"] == "succeeded"

        after_replay = client.get(f"/runs/{run_id}/events?after=2")
        assert after_replay.status_code == 200
        after_frames = list(_iter_sse(after_replay))
        assert [frame["id"] for frame in after_frames] == ["3"]

        # Already at the terminal seq: nothing left, stream closes cleanly.
        exhausted = client.get(f"/runs/{run_id}/events?after=3")
        assert exhausted.status_code == 200
        assert list(_iter_sse(exhausted)) == []


def test_sse_heartbeat_does_not_consume_cursor(run_dir):
    runner = GatedRunner()
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=runner, heartbeat_interval=0.05, poll_interval=0.01)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "heartbeat"})
        run_id = created.json()["id"]
        assert runner.started.wait(2.0)

        events: list[dict] = []
        heartbeats: list[dict] = []
        try:
            with client.stream("GET", f"/runs/{run_id}/events") as response:
                assert response.status_code == 200
                for frame in _iter_sse(response):
                    if "comment" in frame:
                        heartbeats.append(frame)
                        runner.release.set()
                        continue
                    events.append(frame)
                    if frame.get("event") == "run.succeeded":
                        break
        finally:
            runner.release.set()

        assert heartbeats, "expected at least one heartbeat comment frame"
        assert all("id" not in frame for frame in heartbeats)
        assert [int(frame["id"]) for frame in events] == [1, 2, 3]
        assert [frame["event"] for frame in events] == [
            "run.queued",
            "run.running",
            "run.succeeded",
        ]


def test_sse_unknown_run_and_invalid_cursor_return_404_and_410(run_dir):
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    with _test_client(app) as client:
        assert client.get("/runs/does-not-exist/events").status_code == 404
        assert client.get("/runs/does-not-exist/events?after=abc").status_code == 404

        created = client.post("/runs", json={"input": "queued-cursor"})
        run_id = created.json()["id"]
        assert client.get(f"/runs/{run_id}/events?after=abc").status_code == 410
        assert client.get(f"/runs/{run_id}/events?after=-1").status_code == 410
        assert (
                client.get(
                    f"/runs/{run_id}/events",
                    headers={"Last-Event-ID": "oops"},
                ).status_code
                == 410
        )
        assert client.get(f"/runs/{run_id}/events?after=999").status_code == 410


def test_sse_expired_cursor_returns_410_with_bounded_buffer(run_dir):
    from aegis_agent.service import create_app

    app = create_app(
        run_dir / "runs.db",
        runner=RecordingRunner(),
        event_buffer_size=1,
    )
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "bounded"})
        run_id = created.json()["id"]
        _wait_for(app.state.service, run_id, RunStatus.succeeded)

        # Only the newest event (seq 3, the terminal event) is retained.
        assert client.get(f"/runs/{run_id}/events?after=0").status_code == 410
        assert client.get(f"/runs/{run_id}/events?after=1").status_code == 410
        assert (
                client.get(
                    f"/runs/{run_id}/events",
                    headers={"Last-Event-ID": "1"},
                ).status_code
                == 410
        )

        replay = client.get(f"/runs/{run_id}/events?after=2")
        assert replay.status_code == 200
        frames = list(_iter_sse(replay))
        assert [frame["event"] for frame in frames] == ["run.succeeded"]
        assert frames[0]["id"] == "3"

        exhausted = client.get(f"/runs/{run_id}/events?after=3")
        assert exhausted.status_code == 200
        assert list(_iter_sse(exhausted)) == []


def test_event_sequence_is_strictly_increasing_under_concurrent_appends(run_dir):
    store = SQLiteRunStore(run_dir / "runs.db", event_buffer_size=1000)
    try:
        record, created = store.create_run({"input": "concurrent"})
        assert created is True

        threads: list[threading.Thread] = []

        def worker(worker_id: int) -> None:
            for index in range(5):
                appended = store.append_event(
                    record.id,
                    "custom.tick",
                    {"worker": worker_id, "index": index},
                )
                assert appended is not None

        for worker_id in range(8):
            thread = threading.Thread(target=worker, args=(worker_id,))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
            assert not thread.is_alive()

        events = store.list_events(record.id, after=0, limit=100)
        assert [event.seq for event in events] == list(range(1, 42))
        assert len({event.seq for event in events}) == 41
        assert events[0].type == "run.queued"
        tick_workers = sorted(
            event.payload["worker"] for event in events if event.type == "custom.tick"
        )
        assert tick_workers == sorted(worker_id for worker_id in range(8) for _ in range(5))
    finally:
        store.close()


def test_approval_approve_idempotent_conflict_and_h3_token(run_dir):
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "approval"})
        run_id = created.json()["id"]
        service = app.state.service
        context = SecurityContext(user_id="alice", run_id=run_id)
        record = service.create_approval(
            run_id,
            "aid-1",
            operation="tool.write",
            arguments={"path": "report.txt"},
            context=context,
            reason="needs write access",
        )
        assert record is not None
        assert record.status == "pending"

        first = client.post(
            f"/runs/{run_id}/approvals/aid-1",
            json={"decision": "approve", "reason": "ok", "actor": "alice"},
        )
        assert first.status_code == 200
        body = first.json()
        assert body["status"] == "approved"
        assert body["decision"] == "approve"
        assert body["reason"] == "ok"
        assert body["actor"] == "local-dev"
        assert body["claimed_actor"] == "alice"
        token_dict = body["token"]
        assert token_dict["token_id"] == body["token_id"]
        assert token_dict["run_id"] == run_id
        token = ApprovalToken.from_dict(token_dict)
        # H3 ApprovalService validates the issued token with original semantics.
        service.approval_service.verify(
            token,
            "tool.write",
            {"path": "report.txt"},
            context,
            consume=False,
        )

        # Same decision (alias accepted) returns the exact original result.
        duplicate = client.post(
            f"/runs/{run_id}/approvals/aid-1",
            json={"decision": "approved", "reason": "changed", "actor": "bob"},
        )
        assert duplicate.status_code == 200
        assert duplicate.json() == body
        stored = service.get_approval(run_id, "aid-1")
        assert stored is not None
        assert stored.status == "approved"
        assert stored.result == body

        # Opposite decision conflicts and leaves the original result intact.
        conflict = client.post(
            f"/runs/{run_id}/approvals/aid-1",
            json={"decision": "reject", "reason": "no"},
        )
        assert conflict.status_code == 409
        stored_after = service.get_approval(run_id, "aid-1")
        assert stored_after is not None
        assert stored_after.status == "approved"
        assert stored_after.result == body

        # The one-time token still consumes exactly once through H3.
        service.approval_service.verify(
            token,
            "tool.write",
            {"path": "report.txt"},
            context,
        )
        with pytest.raises(PermissionError):
            service.approval_service.verify(
                token,
                "tool.write",
                {"path": "report.txt"},
                context,
            )


def test_approval_reject_idempotent_and_conflict_409(run_dir):
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "reject"})
        run_id = created.json()["id"]
        service = app.state.service
        record = service.create_approval(
            run_id,
            "aid-reject",
            operation="tool.delete",
            arguments={"id": 1},
        )
        assert record is not None

        first = client.post(
            f"/runs/{run_id}/approvals/aid-reject",
            json={"decision": "reject", "reason": "unsafe", "actor": "bob"},
        )
        assert first.status_code == 200
        body = first.json()
        assert body["status"] == "rejected"
        assert body["decision"] == "reject"
        assert body["reason"] == "unsafe"
        assert body["actor"] == "local-dev"
        assert body["claimed_actor"] == "bob"
        assert body["token"] is None
        assert body["token_id"] is None

        duplicate = client.post(
            f"/runs/{run_id}/approvals/aid-reject",
            json={"decision": "rejected"},
        )
        assert duplicate.status_code == 200
        assert duplicate.json() == body

        conflict = client.post(
            f"/runs/{run_id}/approvals/aid-reject",
            json={"decision": "approve"},
        )
        assert conflict.status_code == 409

        stored = service.get_approval(run_id, "aid-reject")
        assert stored is not None
        assert stored.status == "rejected"
        assert stored.result == body


def test_approval_unknown_run_and_unknown_approval_return_404(run_dir):
    from aegis_agent.service import create_app

    app = create_app(run_dir / "runs.db", runner=RecordingRunner(), start=False)
    with _test_client(app) as client:
        assert (
                client.post(
                    "/runs/does-not-exist/approvals/aid-1",
                    json={"decision": "approve"},
                ).status_code
                == 404
        )
        created = client.post("/runs", json={"input": "known-run"})
        run_id = created.json()["id"]
        assert (
                client.post(
                    f"/runs/{run_id}/approvals/missing",
                    json={"decision": "approve"},
                ).status_code
                == 404
        )
        assert (
                client.post(
                    f"/runs/{run_id}/approvals/missing",
                    json={"decision": "reject"},
                ).status_code
                == 404
        )