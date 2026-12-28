"""Regression tests for the two review blockers.

1. Expired durable pending leases must transition to ``unknown`` without
   transferring execution rights; reconciliation converges them and stale owner
   writes are fenced.
2. Non-read-only synchronous generator tools are explicitly rejected before
   approval/idempotency/ledger boundaries; only read-only synchronous
   generators keep streaming pass-through.
"""

import asyncio
import os
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
from aegis_agent.persistent.store import ControlStore, StateConflict
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import AsyncToolDispatcher


@contextmanager
def _windows_private_dir_bridge(root: Path):
    """Let tests exercise the real ControlStore on Windows.

    ControlStore enforces POSIX 0700 directory bits. Windows ``stat()`` reports
    0777 for directories, so this fixture-only bridge presents the private test
    directory as 0700 while ControlStore initializes.
    """
    if os.name != "nt":
        yield
        return
    target = os.path.normcase(os.path.abspath(str(Path(root).expanduser().resolve())))
    real_stat = Path.stat

    def stat_with_private_mode(self, *args, **kwargs):
        info = real_stat(self, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(self))) == target:
            return os.stat_result((0o40700,) + tuple(info)[1:])
        return info

    Path.stat = stat_with_private_mode
    try:
        yield
    finally:
        Path.stat = real_stat


def _writable_temp_base() -> Path:
    candidates = [
        Path(tempfile.gettempdir()),
        Path(__file__).resolve().parents[1] / "data",
    ]
    for base in candidates:
        probe = base / ("aegis-agent-review-fixes-probe-" + uuid4().hex)
        try:
            os.makedirs(probe)
            (probe / "write.tmp").write_bytes(b"ok")
            return base
        except OSError:
            continue
        finally:
            shutil.rmtree(probe, ignore_errors=True)
    raise RuntimeError("no writable temporary directory available for tests")


@pytest.fixture
def new_control_store():
    """Return a factory creating distinct ControlStore instances on one root."""
    base = _writable_temp_base()
    root = base / ("aegis-agent-review-fixes-" + uuid4().hex)
    os.makedirs(root)
    if os.name != "nt":
        os.chmod(root, 0o700)
    else:
        db = sqlite3.connect(str(root / "control.sqlite3"))
        try:
            db.execute("PRAGMA journal_mode=WAL")
        finally:
            db.close()
        from aegis_agent.storage_identity import ensure_database_identity
        ensure_database_identity(root / 'control.sqlite3', adopt_legacy=True)

    def make():
        with _windows_private_dir_bridge(root):
            return ControlStore(root)

    try:
        yield make
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _make_security_context(allowed=("tool.writer_stream",)):
    return SecurityContext(
        user_id="alice",
        tenant_id="tenant-a",
        project_id="project-a",
        run_id="run-a",
        policy_version="policy-1",
        permissions=PermissionSet(
            allowed=frozenset(allowed), max_risk=CapabilityRisk.DESTRUCTIVE
        ),
        resources=frozenset(),
        network_allowed=True,
        sandbox_required=False,
    )


def test_expired_lease_becomes_unknown_without_transferring_execution(
    new_control_store,
):
    store_a = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)
    store_b = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)

    async def scenario():
        first = await store_a.get_or_reserve("lease-key")
        assert first.owner is True

        await asyncio.sleep(0.1)

        # The expired lease must not hand execution rights to store_b.
        with pytest.raises(IdempotencyUnknownError) as excinfo:
            await store_b.get_or_reserve("lease-key")
        assert excinfo.value.key == "lease-key"
        assert "lease expired" in str(excinfo.value)

        assert "lease-key" in store_b.unknown_keys()
        status, outcome = store_a.peek("lease-key")
        assert status == "unknown"
        assert outcome is not None and outcome.unknown is True
        assert isinstance(outcome.error, IdempotencyUnknownError)

        # Fencing: the stale owner cannot commit a terminal result or failure.
        with pytest.raises(StateConflict):
            await store_a.complete("lease-key", "stale")
        with pytest.raises(StateConflict):
            await store_a.fail("lease-key", RuntimeError("stale failure"))

        # Any later caller still observes unknown, never owner=True.
        later = await store_b.get_or_reserve("lease-key")
        assert later.owner is False
        assert later.unknown is True
        assert isinstance(later.error, IdempotencyUnknownError)

    asyncio.run(scenario())


def test_expired_lease_reconcile_converges_to_completed_and_failed(
    new_control_store,
):
    store_a = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)
    store_b = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)

    async def scenario():
        assert (await store_a.get_or_reserve("lease-complete")).owner is True
        assert (await store_a.get_or_reserve("lease-fail")).owner is True
        await asyncio.sleep(0.1)

        for key in ("lease-complete", "lease-fail"):
            with pytest.raises(IdempotencyUnknownError):
                await store_b.get_or_reserve(key)

        await store_b.reconcile(
            "lease-complete", status="completed", result={"ok": True}
        )
        await store_b.reconcile(
            "lease-fail", status="failed", error=ValueError("confirmed failure")
        )
        assert store_b.unknown_keys() == []

        done = await store_a.get_or_reserve("lease-complete")
        assert done.owner is False
        assert done.unknown is False
        assert done.error is None
        assert done.result == {"ok": True}

        failed = await store_a.get_or_reserve("lease-fail")
        assert failed.owner is False
        assert failed.unknown is False
        assert failed.result is None
        assert isinstance(failed.error, ValueError)
        assert str(failed.error) == "confirmed failure"

    asyncio.run(scenario())


def test_expired_lease_old_owner_write_rejected_without_peer_observation(
    new_control_store,
):
    store = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)

    async def scenario():
        assert (await store.get_or_reserve("owner-lease")).owner is True
        await asyncio.sleep(0.1)
        with pytest.raises(StateConflict):
            await store.complete("owner-lease", "late result")
        status, outcome = store.peek("owner-lease")
        assert status == "unknown"
        assert outcome is not None and outcome.unknown is True

    asyncio.run(scenario())


def test_dispatcher_expired_lease_does_not_double_execute(new_control_store):
    async def scenario():
        calls = []
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow(value):
            calls.append(value)
            started.set()
            await release.wait()
            return f"done-{value}"

        slow.tool_info = {
            "tool_name": "slow",
            "tool_description": "slow read-only tool",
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
        first_dispatcher = AsyncToolDispatcher(
            {"slow": slow},
            idempotency_store=ControlStoreIdempotencyStore(
                new_control_store(), lease_seconds=0.05
            ),
        )
        second_dispatcher = AsyncToolDispatcher(
            {"slow": slow},
            idempotency_store=ControlStoreIdempotencyStore(
                new_control_store(), lease_seconds=0.05
            ),
        )
        session = "lease-dispatcher-session"
        params = {"value": "x"}
        first_task = asyncio.create_task(
            first_dispatcher.dispatch("slow", params, session_id=session)
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert calls == ["x"]

        await asyncio.sleep(0.1)
        with pytest.raises(IdempotencyUnknownError):
            await second_dispatcher.dispatch("slow", params, session_id=session)
        assert calls == ["x"]

        release.set()
        with pytest.raises(StateConflict):
            await first_task
        assert calls == ["x"]

        await second_dispatcher.reconcile(
            "slow", params, session_id=session, status="completed", result="reconciled"
        )
        assert (
            await second_dispatcher.dispatch("slow", params, session_id=session)
            == "reconciled"
        )
        assert calls == ["x"]

    asyncio.run(scenario())


class _ExplodingLedger:
    """Fail if the rejected generator path touches the side-effect ledger."""

    def __getattr__(self, name):
        raise AssertionError(f"ledger.{name} must not be touched")


@pytest.mark.parametrize("side_effect", ["write", "external", "unknown"])
def test_non_read_only_sync_generator_is_rejected_without_execution(side_effect):
    calls = []

    def writer_stream(value):
        calls.append(value)
        yield "chunk"

    writer_stream.tool_info = {
        "tool_name": "writer_stream",
        "tool_description": "non-read-only sync generator",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": True,
            }
        ],
        "side_effect": side_effect,
    }
    service = ApprovalService()
    context = _make_security_context()
    dispatcher = AsyncToolDispatcher(
        {"writer_stream": writer_stream},
        {"writer_stream": writer_stream.tool_info},
        approval_verifier=service.verifier(),
        ledger=_ExplodingLedger(),
    )
    params = {"value": "x"}
    session = "generator-reject-session"
    token = service.issue_for_tool(
        "writer_stream", params, context, session_id=session
    )

    async def scenario():
        first = await dispatcher.dispatch(
            "writer_stream",
            params,
            session_id=session,
            approval_token=token,
            security_context=context,
        )
        second = await dispatcher.dispatch(
            "writer_stream",
            params,
            session_id=session,
            approval_token=token,
            security_context=context,
        )
        return first, second

    first, second = asyncio.run(scenario())
    for result in (first, second):
        assert isinstance(result, str)
        assert "[LA-TOOL]" in result
        assert "writer_stream" in result
        assert "synchronous generator" in result
        assert "rejected" in result
    # Same key never executes the generator body, and the approval token is not
    # consumed because the tool is rejected before the approval boundary.
    assert calls == []
    assert token.consumed_at is None


def test_read_only_sync_generator_still_streams():
    seen = []

    def reader_stream():
        seen.append("entered")
        yield "chunk-0"
        yield "chunk-1"

    reader_stream.tool_info = {
        "tool_name": "reader_stream",
        "tool_description": "read-only sync generator",
        "tool_params": [],
        "side_effect": "read_only",
    }
    dispatcher = AsyncToolDispatcher(
        {"reader_stream": reader_stream},
        {"reader_stream": reader_stream.tool_info},
    )

    async def scenario():
        stream = await dispatcher.dispatch("reader_stream", {})
        assert not isinstance(stream, str)
        return list(stream)

    assert asyncio.run(scenario()) == ["chunk-0", "chunk-1"]
    assert seen == ["entered"]
