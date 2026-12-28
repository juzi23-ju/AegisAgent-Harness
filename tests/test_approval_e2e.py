"""End-to-end approval closure tests: HTTP run -> tool approval -> HTTP decision.

Fake model client and fake side-effecting tool are injected; no real model or
network call is made.  The real ExecutionService, AegisAgentRunner,
AsyncToolDispatcher, H3 ApprovalService and FastAPI app are exercised:

(a) submit -> SSE waiting_approval -> HTTP approve -> succeeded, side effect
    exactly once and the one-time token is consumed once;
(b) reject -> run failed with a clear error, side effect zero;
(c) approval timeout -> run failed without executing the tool, side effect
    zero (the timeout is configured through AEGIS_APPROVAL_TIMEOUT).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from aegis_agent.core import AegisAgent
from aegis_agent.security import ApprovalToken, SecurityContext, canonical_digest
from aegis_agent.service import (
    DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    ExecutionService,
    AegisAgentRunner,
    RunStatus,
    create_app,
)


@pytest.fixture
def run_dir():
    """Per-test temp directory created with default permissions."""

    path = Path(tempfile.gettempdir()) / f"aegis-agent-approval-e2e-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _test_client(app):
    pytest.importorskip("fastapi")
    from tests._streaming_testclient import StreamingTestClient

    return StreamingTestClient(app)


def _iter_sse(response):
    """Parse an SSE response body into frame dictionaries."""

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


def _wait_for_sse_event(client, run_id, event_type):
    with client.stream("GET", f"/runs/{run_id}/events") as response:
        assert response.status_code == 200
        for frame in _iter_sse(response):
            if "comment" in frame:
                continue
            if frame.get("event") == event_type:
                return frame
    raise AssertionError(f"SSE event {event_type!r} was not observed")


def _replay_after(client, run_id, seq):
    response = client.get(f"/runs/{run_id}/events?after={seq}")
    assert response.status_code == 200
    return [frame for frame in _iter_sse(response) if "comment" not in frame]


class ToolThenReplyCompletions:
    """Fake non-streaming model: first call emits one tool call, then replies."""

    def __init__(self, tool_name, tool_arguments):
        self.tool_name = tool_name
        self.tool_arguments = tool_arguments
        self.calls = []

    def create(self, **params):
        self.calls.append(params)
        if len(self.calls) == 1:
            tool_call = SimpleNamespace(
                id="call_charge_1",
                function=SimpleNamespace(
                    name=self.tool_name,
                    arguments=json.dumps(self.tool_arguments),
                ),
            )
            message = SimpleNamespace(content=None, tool_calls=[tool_call])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        message = SimpleNamespace(content="charge-complete", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _make_charge_tool(side_effects, tool_name="charge_card"):
    def charge_card(amount: int, currency: str):
        side_effects.append({"amount": amount, "currency": currency})
        return {"charged": amount, "currency": currency}

    charge_card.tool_info = {
        "tool_name": tool_name,
        "tool_description": "Charge a customer card; side-effecting write tool.",
        "tool_params": [
            {
                "name": "amount",
                "type": "integer",
                "description": "amount to charge",
                "required": True,
            },
            {
                "name": "currency",
                "type": "string",
                "description": "currency code",
                "required": True,
            },
        ],
        "side_effect": "write",
    }
    return charge_card


def _make_agent_factory(tool_name, tool_arguments, side_effects):
    created_agents = []
    completions_list = []

    def factory():
        tool = _make_charge_tool(side_effects, tool_name)
        agent = AegisAgent(
            model="gpt-4o-mini",
            api_key="test-key",
            base_url="http://127.0.0.1:9/v1",
            auto_discover_skills=False,
            tools=[tool],
        )
        completions = ToolThenReplyCompletions(tool_name, tool_arguments)
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        created_agents.append(agent)
        completions_list.append(completions)
        return agent

    return factory, created_agents, completions_list


def _wait_terminal(service, run_id, status, timeout=15.0):
    record = service.wait_for_terminal(run_id, timeout=timeout)
    assert record is not None
    assert record.status == status, (
        f"expected {status}, got {record.status} ({record.error})"
    )
    return record


def test_approve_executes_tool_exactly_once_and_consumes_token_once(run_dir):
    side_effects = []
    tool_arguments = {"amount": 100, "currency": "CNY"}
    factory, created_agents, completions = _make_agent_factory(
        "charge_card", tool_arguments, side_effects
    )
    app = create_app(
        run_dir / "approve.db",
        runner=AegisAgentRunner(agent_factory=factory),
        approval_timeout=30.0,
    )
    with _test_client(app) as client:
        created = client.post(
            "/runs",
            json={"input": "charge the card"},
            headers={"Idempotency-Key": "approve-1"},
        )
        assert created.status_code == 202
        run_id = created.json()["id"]

        waiting = _wait_for_sse_event(client, run_id, "run.waiting_approval")
        data = waiting["data"]
        assert data["status"] == "waiting_approval"
        assert data["tool_name"] == "charge_card"
        approval_id = data["approval_id"]
        assert isinstance(approval_id, str) and approval_id.startswith("apr_")
        waiting_seq = int(waiting["id"])

        assert side_effects == []
        assert client.get(f"/runs/{run_id}").json()["status"] == "waiting_approval"

        decision = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={
                "decision": "approve",
                "reason": "amount verified",
                "actor": "tester",
            },
        )
        assert decision.status_code == 200
        body = decision.json()
        assert body["status"] == "approved"
        token_dict = body["token"]
        assert token_dict["run_id"] == run_id
        assert token_dict["tool_name"] == "charge_card"
        assert token_dict["tool_version"] == "1"
        assert token_dict["arguments_digest"] == canonical_digest(tool_arguments)

        # Repeating the same decision is idempotent and does not re-execute.
        duplicate = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={"decision": "approved"},
        )
        assert duplicate.status_code == 200
        assert duplicate.json() == body

        service = app.state.service
        record = _wait_terminal(service, run_id, RunStatus.succeeded)
        assert record.result == "charge-complete"
        assert side_effects == [{"amount": 100, "currency": "CNY"}]
        assert len(created_agents) == 1
        assert len(completions[0].calls) == 2

        frames = _replay_after(client, run_id, waiting_seq)
        assert any(
            frame.get("event") == "run.running"
            and frame["data"].get("resumed") is True
            and frame["data"].get("approval_id") == approval_id
            for frame in frames
        )
        assert frames[-1]["event"] == "run.succeeded"
        assert frames[-1]["data"]["status"] == "succeeded"
        assert frames[-1]["data"]["result"] == "charge-complete"

        # The issued token is bound to the tool name/version, canonical
        # parameters and H2 idempotency key, and was consumed exactly once.
        approval = service.get_approval(run_id, approval_id)
        assert approval is not None and approval.status == "approved"
        request_payload = approval.request
        binding = request_payload["tool_binding"]
        assert binding["tool_name"] == "charge_card"
        assert binding["tool_version"] == "1"
        idempotency_key = binding["idempotency_key"]
        assert isinstance(idempotency_key, str) and idempotency_key
        assert token_dict["idempotency_key"] == idempotency_key

        token = ApprovalToken.from_dict(token_dict)
        context = SecurityContext.from_dict(request_payload["context"])
        with pytest.raises(PermissionError, match="consumed"):
            service.approval_service.verify(
                token,
                "charge_card",
                tool_arguments,
                context,
                tool_name="charge_card",
                tool_version="1",
                idempotency_key=idempotency_key,
            )
        # Still exactly one side effect after the duplicate decision and replay.
        assert side_effects == [{"amount": 100, "currency": "CNY"}]


def test_reject_fails_run_without_side_effect(run_dir):
    side_effects = []
    tool_arguments = {"amount": 50, "currency": "USD"}
    factory, _, _ = _make_agent_factory(
        "charge_card", tool_arguments, side_effects
    )
    app = create_app(
        run_dir / "reject.db",
        runner=AegisAgentRunner(agent_factory=factory),
        approval_timeout=30.0,
    )
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "charge the card"})
        assert created.status_code == 202
        run_id = created.json()["id"]

        waiting = _wait_for_sse_event(client, run_id, "run.waiting_approval")
        approval_id = waiting["data"]["approval_id"]
        waiting_seq = int(waiting["id"])
        assert waiting["data"]["tool_name"] == "charge_card"

        decision = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={"decision": "reject", "reason": "suspicious", "actor": "reviewer"},
        )
        assert decision.status_code == 200
        body = decision.json()
        assert body["status"] == "rejected"
        assert body["token"] is None
        assert body["token_id"] is None

        service = app.state.service
        record = _wait_terminal(service, run_id, RunStatus.failed)
        assert "rejected" in (record.error or "").lower()
        assert "charge_card" in (record.error or "")
        assert "not executed" in (record.error or "").lower()
        assert side_effects == []

        conflict = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={"decision": "approve"},
        )
        assert conflict.status_code == 409

        frames = _replay_after(client, run_id, waiting_seq)
        assert frames[-1]["event"] == "run.failed"
        assert frames[-1]["data"]["status"] == "failed"
        assert side_effects == []


def test_timeout_fails_run_without_side_effect(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_APPROVAL_TIMEOUT", "0.2")
    side_effects = []
    tool_arguments = {"amount": 10, "currency": "CNY"}
    factory, _, _ = _make_agent_factory(
        "charge_card", tool_arguments, side_effects
    )
    app = create_app(
        run_dir / "timeout.db",
        runner=AegisAgentRunner(agent_factory=factory),
    )
    with _test_client(app) as client:
        created = client.post("/runs", json={"input": "charge the card"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        service = app.state.service
        assert service.approval_timeout == pytest.approx(0.2)

        waiting = _wait_for_sse_event(client, run_id, "run.waiting_approval")
        approval_id = waiting["data"]["approval_id"]
        waiting_seq = int(waiting["id"])
        assert waiting["data"]["tool_name"] == "charge_card"

        record = _wait_terminal(service, run_id, RunStatus.failed)
        error = (record.error or "").lower()
        assert "timed out" in error
        assert approval_id in (record.error or "")
        assert "charge_card" in (record.error or "")
        assert side_effects == []

        approval = service.get_approval(run_id, approval_id)
        assert approval is not None
        assert approval.status == "expired"
        assert approval.decision == "expire"
        assert approval.result is not None
        assert approval.result["token"] is None

        frames = _replay_after(client, run_id, waiting_seq)
        assert frames[-1]["event"] == "run.failed"
        assert frames[-1]["data"]["status"] == "failed"

        # A late approval after timeout cannot execute the tool or revive the
        # failed run.
        late = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={"decision": "approve"},
        )
        assert late.status_code == 409
        still = service.get_approval(run_id, approval_id)
        assert still is not None and still.status == "expired"
        assert still.result is not None and still.result["token"] is None
        assert client.get(f"/runs/{run_id}").json()["status"] == "failed"
        assert side_effects == []


def test_approval_timeout_configuration(monkeypatch):
    class NoopRunner:
        def __call__(self, input_value, cancellation_token):
            return input_value

    monkeypatch.delenv("AEGIS_APPROVAL_TIMEOUT", raising=False)
    monkeypatch.delenv("AEGIS_APPROVAL_TIMEOUT_SECONDS", raising=False)
    service = ExecutionService(runner=NoopRunner(), start=False)
    try:
        assert service.approval_timeout == DEFAULT_APPROVAL_TIMEOUT_SECONDS == 300.0
    finally:
        service.close()

    service = ExecutionService(
        runner=NoopRunner(), start=False, approval_timeout=0.5
    )
    try:
        assert service.approval_timeout == 0.5
    finally:
        service.close()

    monkeypatch.setenv("AEGIS_APPROVAL_TIMEOUT", "1.25")
    service = ExecutionService(runner=NoopRunner(), start=False)
    try:
        assert service.approval_timeout == pytest.approx(1.25)
    finally:
        service.close()

    with pytest.raises(ValueError):
        ExecutionService(runner=NoopRunner(), start=False, approval_timeout=0)