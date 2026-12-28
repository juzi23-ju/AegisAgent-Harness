"""Regression tests for R4 review fixes.

Covers persisted cancel precedence over terminal settle and approval
expiry/terminal handling so no approval token is issued after timeout,
cancellation or a terminal run.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aegis_agent.cancellation import CancellationToken
from aegis_agent.service import (
    ExecutionService,
    RunCancelled,
    RunStatus,
    SQLiteRunStore,
)
from aegis_agent.service.approvals import ApprovalTimeoutError, ToolApprovalGate
from aegis_agent.service.models import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_EXPIRED,
    APPROVAL_STATUS_PENDING,
    ApprovalConflictError,
    ApprovalRecord,
)


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-r4-fixes-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class NoopRunner:
    def __call__(self, input_value, cancellation_token):
        return input_value


class CountingApprovalService:
    def __init__(self):
        self.issue_calls = 0

    def issue(self, *args, **kwargs):
        self.issue_calls += 1
        raise AssertionError("approval_service.issue() must not be called")


# -- P2-1 persisted cancel wins terminal settle -----------------------------


@pytest.mark.parametrize("settle", ["succeeded", "failed"])
def test_persisted_cancel_wins_terminal_settle(run_dir, settle):
    store = SQLiteRunStore(run_dir / f"cancel-wins-{settle}.db")
    try:
        run, _ = store.create_run("job")
        assert store.claim_run(run.id, instance_id="instance-x") is True
        assert store.request_cancel(run.id, "user cancelled") is not None
        if settle == "succeeded":
            record = store.mark_succeeded(run.id, {"ok": True})
        else:
            record = store.mark_failed(run.id, "worker boom")
        assert record is not None
        assert record.status == RunStatus.cancelled
        assert record.result is None
        assert record.error == "user cancelled"
        events = store.list_events(run.id, limit=100)
        types = [event.type for event in events]
        assert types.count("run.cancelled") == 1
        assert "run.succeeded" not in types
        assert "run.failed" not in types
        cancelled = next(
            event for event in events if event.type == "run.cancelled"
        )
        assert cancelled.is_terminal is True
        assert cancelled.payload["status"] == "cancelled"
        assert cancelled.payload["error"] == "user cancelled"
    finally:
        store.close()


def test_persisted_cancel_wins_mark_failed_while_waiting_approval(run_dir):
    store = SQLiteRunStore(run_dir / "cancel-waiting.db")
    try:
        run, _ = store.create_run("needs approval")
        assert store.claim_run(run.id, instance_id="instance-x") is True
        assert store.mark_waiting_approval(run.id, "apr-1", "tool") is not None
        assert store.request_cancel(run.id, "stop") is not None
        record = store.mark_failed(run.id, "rejected after cancel")
        assert record is not None
        assert record.status == RunStatus.cancelled
        assert record.result is None
        assert record.error == "stop"
        types = [e.type for e in store.list_events(run.id, limit=100)]
        assert types.count("run.cancelled") == 1
        assert "run.failed" not in types
    finally:
        store.close()


def test_mark_succeeded_without_cancel_still_succeeds(run_dir):
    store = SQLiteRunStore(run_dir / "no-cancel.db")
    try:
        run, _ = store.create_run("job")
        assert store.claim_run(run.id, instance_id="instance-x") is True
        record = store.mark_succeeded(run.id, {"ok": True})
        assert record is not None
        assert record.status == RunStatus.succeeded
        assert record.result == {"ok": True}
        types = [e.type for e in store.list_events(run.id, limit=100)]
        assert types.count("run.succeeded") == 1
        assert "run.cancelled" not in types
    finally:
        store.close()


# -- P2-2 approval expiry / terminal conflicts ------------------------------


def test_expired_approval_conflicts_without_issuing_token(run_dir):
    counting = CountingApprovalService()
    service = ExecutionService(
        run_dir / "expired.db",
        runner=NoopRunner(),
        start=False,
        approval_service=counting,
    )
    try:
        run, _ = service.store.create_run("work")
        assert service.store.claim_run(run.id, instance_id="instance-x") is True
        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        approval = service.request_tool_approval(
            run.id,
            "apr_expired",
            tool_name="charge_card",
            expires_at=past,
        )
        assert approval is not None
        assert approval.request["expires_at"] == past
        with pytest.raises(ApprovalConflictError) as excinfo:
            service.decide_approval(run.id, "apr_expired", "approve")
        assert excinfo.value.record is not None
        assert excinfo.value.record.status == APPROVAL_STATUS_EXPIRED
        assert counting.issue_calls == 0
        stored = service.get_approval(run.id, "apr_expired")
        assert stored is not None
        assert stored.status == APPROVAL_STATUS_EXPIRED
        assert stored.decision == "expire"
        assert stored.result is not None
        assert stored.result["token"] is None
        assert stored.result["reason"] == "expired"
    finally:
        service.close()


@pytest.mark.parametrize("terminal", ["failed", "cancelled"])
def test_pending_approval_expires_when_run_terminal(run_dir, terminal):
    counting = CountingApprovalService()
    service = ExecutionService(
        run_dir / f"terminal-{terminal}.db",
        runner=NoopRunner(),
        start=False,
        approval_service=counting,
    )
    try:
        run, _ = service.store.create_run("work")
        assert service.store.claim_run(run.id, instance_id="instance-x") is True
        assert service.create_approval(run.id, "apr_terminal") is not None
        if terminal == "failed":
            settled = service.store.mark_failed(run.id, "boom")
        else:
            settled = service.store.mark_cancelled(run.id, "stopped")
        assert settled is not None and settled.status == RunStatus(terminal)
        with pytest.raises(ApprovalConflictError):
            service.decide_approval(run.id, "apr_terminal", "approve")
        stored = service.get_approval(run.id, "apr_terminal")
        assert stored is not None
        assert stored.status == APPROVAL_STATUS_EXPIRED
        assert stored.result is not None
        assert stored.result["token"] is None
        assert stored.result["reason"] == "terminal"
        assert counting.issue_calls == 0
        with pytest.raises(ApprovalConflictError):
            service.decide_approval(run.id, "apr_terminal", "approve")
        again = service.get_approval(run.id, "apr_terminal")
        assert again is not None and again.status == APPROVAL_STATUS_EXPIRED
        assert counting.issue_calls == 0
    finally:
        service.close()


def test_manual_approval_without_expiry_still_decidable(run_dir):
    service = ExecutionService(
        run_dir / "manual.db",
        runner=NoopRunner(),
        start=False,
    )
    try:
        run, _ = service.store.create_run("manual work")
        assert service.store.claim_run(run.id, instance_id="instance-x") is True
        approval = service.create_approval(run.id, "apr_manual")
        assert approval is not None
        assert "expires_at" not in approval.request
        decided, created = service.decide_approval(run.id, "apr_manual", "approve")
        assert created is True
        assert decided.status == APPROVAL_STATUS_APPROVED
        assert decided.result is not None and decided.result["token"] is not None
        assert service.store.mark_failed(run.id, "after approve") is not None
        repeat, repeat_created = service.decide_approval(
            run.id, "apr_manual", "approve"
        )
        assert repeat_created is False
        assert repeat.status == APPROVAL_STATUS_APPROVED
        assert repeat.result == decided.result
    finally:
        service.close()


# -- Gate timeout / cancellation expiry behaviour ---------------------------


class FakeGateService:
    def __init__(self):
        self.records: dict[tuple[str, str], ApprovalRecord] = {}
        self.expire_calls: list[tuple[str, str, str | None]] = []
        self.expires_at: str | None = None
        self.on_get = None

    def request_tool_approval(
            self, run_id, approval_id, *, expires_at=None, **kwargs
    ):
        self.expires_at = expires_at
        record = ApprovalRecord(
            run_id=run_id,
            approval_id=approval_id,
            status=APPROVAL_STATUS_PENDING,
            request={"expires_at": expires_at},
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.records[(run_id, approval_id)] = record
        return record

    def get_approval(self, run_id, approval_id):
        if self.on_get is not None:
            callback = self.on_get
            self.on_get = None
            callback()
        return self.records.get((run_id, approval_id))

    def expire_approval(self, run_id, approval_id, reason=None):
        self.expire_calls.append((run_id, approval_id, reason))
        record = self.records.get((run_id, approval_id))
        if record is None:
            return None
        if record.status != APPROVAL_STATUS_PENDING:
            return record
        now = datetime.now(timezone.utc).isoformat()
        updated = ApprovalRecord(
            run_id=record.run_id,
            approval_id=record.approval_id,
            status=APPROVAL_STATUS_EXPIRED,
            request=record.request,
            decision="expire",
            result={
                "run_id": run_id,
                "approval_id": approval_id,
                "status": APPROVAL_STATUS_EXPIRED,
                "decision": "expire",
                "reason": reason,
                "actor": None,
                "claimed_actor": None,
                "token": None,
                "token_id": None,
                "decided_at": now,
            },
            created_at=record.created_at,
            decided_at=now,
        )
        self.records[(run_id, approval_id)] = updated
        return updated

    def resume_after_approval(self, run_id, approval_id):
        return None


def test_gate_timeout_expires_approval():
    fake = FakeGateService()
    gate = ToolApprovalGate(
        fake, run_id="run-1", timeout=0.01, poll_interval=0.001
    )
    with pytest.raises(ApprovalTimeoutError):
        asyncio.run(
            gate(
                tool_name="charge_card",
                tool_params={"amount": 1},
                side_effect="write",
            )
        )
    assert len(fake.expire_calls) == 1
    run_id, approval_id, reason = fake.expire_calls[0]
    assert run_id == "run-1"
    assert approval_id.startswith("apr_")
    assert reason and "timed out" in reason
    assert isinstance(fake.expires_at, str)
    assert datetime.fromisoformat(fake.expires_at).tzinfo is not None
    stored = fake.records[("run-1", approval_id)]
    assert stored.status == APPROVAL_STATUS_EXPIRED


def test_gate_cancel_after_approval_expires_pending():
    fake = FakeGateService()
    token = CancellationToken(run_id="run-1")
    fake.on_get = lambda: token.cancel("stop now")
    gate = ToolApprovalGate(
        fake,
        run_id="run-1",
        cancellation_token=token,
        timeout=1.0,
        poll_interval=0.001,
    )
    with pytest.raises(RunCancelled):
        asyncio.run(
            gate(tool_name="charge_card", tool_params={}, side_effect="write")
        )
    assert len(fake.expire_calls) == 1
    run_id, approval_id, reason = fake.expire_calls[0]
    assert run_id == "run-1"
    assert reason == "stop now"
    stored = fake.records[("run-1", approval_id)]
    assert stored.status == APPROVAL_STATUS_EXPIRED


def test_gate_cancel_does_not_expire_approved():
    fake = FakeGateService()
    token = CancellationToken(run_id="run-1")

    def approve_and_cancel():
        record = next(iter(fake.records.values()))
        fake.records[(record.run_id, record.approval_id)] = ApprovalRecord(
            run_id=record.run_id,
            approval_id=record.approval_id,
            status=APPROVAL_STATUS_APPROVED,
            request=record.request,
            decision="approve",
            result={"token": {"run_id": record.run_id}, "token_id": "tok-1"},
            created_at=record.created_at,
            decided_at=datetime.now(timezone.utc).isoformat(),
        )
        token.cancel("stop now")

    fake.on_get = approve_and_cancel
    gate = ToolApprovalGate(
        fake,
        run_id="run-1",
        cancellation_token=token,
        timeout=1.0,
        poll_interval=0.001,
    )
    with pytest.raises(RunCancelled):
        asyncio.run(
            gate(tool_name="charge_card", tool_params={}, side_effect="write")
        )
    assert fake.expire_calls == []
    stored = next(iter(fake.records.values()))
    assert stored.status == APPROVAL_STATUS_APPROVED