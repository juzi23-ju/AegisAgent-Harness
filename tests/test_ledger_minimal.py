"""Tests for the H3 phase 3 minimal side-effect reservation ledger."""

import asyncio
import os
import shutil
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
from aegis_agent.persistent.ledger import (
    LEDGER_FROZEN,
    LEDGER_RELEASED,
    LEDGER_RESERVED,
    LEDGER_SETTLED,
    MinimalLedger,
)
from aegis_agent.persistent.store import ControlStore, StateConflict
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)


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
        probe = base / ("aegis-agent-ledger-tmp-probe-" + uuid4().hex)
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
    root = base / ("aegis-agent-ledger-" + uuid4().hex)
    os.makedirs(root)
    if os.name != "nt":
        os.chmod(root, 0o700)
    else:
        # Some restricted Windows sandboxes deny SQLite's rollback-journal file
        # creation; WAL is persistent and works there too.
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


def _attach_tool_info(func, name, *, side_effect=SIDE_EFFECT_WRITE, version=None):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": False,
            },
        ],
        "side_effect": side_effect,
    }
    if version is not None:
        func.tool_info["tool_version"] = version
    return func


def _make_context(*, allowed=("tool.writer",)):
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
        network_allowed=False,
        sandbox_required=False,
    )


def _make_ledger_dispatcher(store, *tools, service=None):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    ledger = MinimalLedger(store)
    idempotency_store = ControlStoreIdempotencyStore(store)
    kwargs = {}
    if service is not None:
        kwargs["approval_verifier"] = service.verifier()
    dispatcher = AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        idempotency_store=idempotency_store,
        ledger=ledger,
        **kwargs,
    )
    return dispatcher, ledger, idempotency_store, registry


# ---------------------------------------------------------------------------
# MinimalLedger state machine tests
# ---------------------------------------------------------------------------


def test_reserve_and_settle(new_control_store):
    ledger = MinimalLedger(new_control_store())

    reserved = ledger.reserve("op-1")
    assert reserved["status"] == LEDGER_RESERVED
    assert reserved["key"] == "op-1"
    assert reserved["revision"] == 1
    assert ledger.get("op-1")["status"] == LEDGER_RESERVED

    settled = ledger.settle("op-1")
    assert settled["status"] == LEDGER_SETTLED
    assert settled["revision"] == 2
    assert "settled_at" in settled
    assert ledger.get("op-1")["status"] == LEDGER_SETTLED

    # The ledger is durable in ControlStore records without schema changes.
    reopened = MinimalLedger(new_control_store())
    assert reopened.get("op-1")["status"] == LEDGER_SETTLED


def test_duplicate_settle_is_idempotent(new_control_store):
    ledger = MinimalLedger(new_control_store())
    ledger.reserve("op-dup")

    first = ledger.settle("op-dup")
    second = ledger.settle("op-dup")

    assert first["status"] == second["status"] == LEDGER_SETTLED
    assert second["revision"] == first["revision"]
    assert second["settled_at"] == first["settled_at"]
    assert ledger.get("op-dup")["revision"] == first["revision"]


def test_release_then_reserve_again(new_control_store):
    ledger = MinimalLedger(new_control_store())
    ledger.reserve("op-release")

    released = ledger.release("op-release")
    assert released["status"] == LEDGER_RELEASED
    assert "released_at" in released

    duplicate_release = ledger.release("op-release")
    assert duplicate_release["revision"] == released["revision"]

    reserved_again = ledger.reserve("op-release")
    assert reserved_again["status"] == LEDGER_RESERVED
    assert reserved_again["reserve_count"] == 2
    assert reserved_again["revision"] > released["revision"]

    settled = ledger.settle("op-release")
    assert settled["status"] == LEDGER_SETTLED


def test_unknown_freeze_does_not_release(new_control_store):
    ledger = MinimalLedger(new_control_store())
    ledger.reserve("op-unknown")

    frozen = ledger.freeze("op-unknown", reason="tool timed out")
    assert frozen["status"] == LEDGER_FROZEN
    assert frozen["reason"] == "tool timed out"

    # Duplicate freeze with the same reason is an idempotent no-op.
    duplicate = ledger.freeze("op-unknown", reason="tool timed out")
    assert duplicate["revision"] == frozen["revision"]

    # A frozen key is held, not released or re-reservable.
    with pytest.raises(StateConflict):
        ledger.release("op-unknown")
    with pytest.raises(StateConflict):
        ledger.settle("op-unknown")
    with pytest.raises(StateConflict):
        ledger.reserve("op-unknown")
    assert ledger.get("op-unknown")["status"] == LEDGER_FROZEN

    # The frozen hold survives a fresh store instance.
    assert MinimalLedger(new_control_store()).get("op-unknown")["status"] == LEDGER_FROZEN


def test_reconcile_after_freeze_settles_or_releases(new_control_store):
    ledger = MinimalLedger(new_control_store())

    ledger.reserve("op-settle")
    ledger.freeze("op-settle", reason="timeout")
    settled = ledger.reconcile("op-settle", status="settled")
    assert settled["status"] == LEDGER_SETTLED
    assert "reconciled_at" in settled
    assert "settled_at" in settled

    # Repeating the same verdict is idempotent; flipping it is rejected.
    duplicate = ledger.reconcile("op-settle", status="settled")
    assert duplicate["revision"] == settled["revision"]
    with pytest.raises(StateConflict):
        ledger.reconcile("op-settle", status="released")
    with pytest.raises(StateConflict):
        ledger.release("op-settle")

    ledger.reserve("op-release")
    ledger.freeze("op-release", reason="timeout")
    released = ledger.reconcile("op-release", outcome="released")
    assert released["status"] == LEDGER_RELEASED
    assert "reconciled_at" in released
    # Reconciliation to released frees the key for a new reservation.
    reserved_again = ledger.reserve("op-release")
    assert reserved_again["status"] == LEDGER_RESERVED
    assert reserved_again["reserve_count"] == 2

    # Only frozen (unknown) entries may be reconciled.
    ledger.reserve("op-pending")
    with pytest.raises(StateConflict):
        ledger.reconcile("op-pending", status="settled")
    ledger.release("op-pending")
    with pytest.raises(KeyError):
        ledger.settle("op-missing")
    with pytest.raises(KeyError):
        ledger.release("op-missing")
    with pytest.raises(KeyError):
        ledger.freeze("op-missing")


def test_concurrent_reserve_only_one_succeeds(new_control_store):
    count = 4
    ledgers = [MinimalLedger(new_control_store()) for _ in range(count)]
    barrier = threading.Barrier(count)
    results = [None] * count
    errors = []

    def run(index):
        try:
            barrier.wait(timeout=5)
            results[index] = ledgers[index].reserve("shared-key")
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert all(isinstance(exc, StateConflict) for exc in errors)
    assert len(errors) == count - 1
    assert sum(result is not None for result in results) == 1

    final = MinimalLedger(new_control_store()).get("shared-key")
    assert final["status"] == LEDGER_RESERVED
    assert final["reserve_count"] == 1


# ---------------------------------------------------------------------------
# Dispatcher integration tests
# ---------------------------------------------------------------------------


def test_dispatcher_reserves_before_execution_and_settles_on_success(new_control_store):
    store = new_control_store()
    calls = []
    observed = {}

    def writer(value="default"):
        calls.append(value)
        observed["ledger_status"] = ledger.get(key)["status"]
        return "ok"

    _attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = _make_context()
    dispatcher, ledger, idempotency_store, _ = _make_ledger_dispatcher(
        store, writer, service=service
    )
    params = {"value": "x"}
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    token = service.issue_for_tool("writer", params, context, session_id="s1")

    result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert result == "ok"
    assert calls == ["x"]
    # The reservation existed while the tool was running.
    assert observed == {"ledger_status": LEDGER_RESERVED}
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store.peek(key)[0] == "completed"


def test_dispatcher_releases_ledger_on_explicit_tool_failure(new_control_store):
    store = new_control_store()
    calls = []

    def failing(value="default"):
        calls.append(value)
        raise ValueError("boom")

    _attach_tool_info(failing, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = _make_context()
    dispatcher, ledger, idempotency_store, _ = _make_ledger_dispatcher(
        store, failing, service=service
    )
    params = {"value": "x"}
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    token = service.issue_for_tool("writer", params, context, session_id="s1")

    result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert "ValueError" in result and "boom" not in result
    assert calls == ["x"]
    assert ledger.get(key)["status"] == LEDGER_RELEASED
    assert idempotency_store.peek(key)[0] == "completed"

    # Replaying the same invocation returns the cached error and does not
    # reserve the ledger a second time or re-execute the tool.
    cached = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id="s1", security_context=context
        )
    )
    assert cached == result
    assert calls == ["x"]
    assert ledger.get(key)["status"] == LEDGER_RELEASED
    assert ledger.get(key)["reserve_count"] == 1


def test_dispatcher_freezes_unknown_on_timeout_and_reconcile_settles(new_control_store):
    store = new_control_store()
    calls = []

    async def slow(value="default"):
        calls.append(value)
        await asyncio.sleep(1)
        return "late"

    _attach_tool_info(slow, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = _make_context()
    dispatcher, ledger, _, _ = _make_ledger_dispatcher(store, slow, service=service)
    params = {"value": "x"}
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    token = service.issue_for_tool("writer", params, context, session_id="s1")

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                timeout=0.02,
                approval_token=token,
                security_context=context,
            )
        record = ledger.get(key)
        assert record["status"] == LEDGER_FROZEN
        assert "timed out" in record["reason"]
        # Timeout/freeze never releases the hold.
        with pytest.raises(StateConflict):
            ledger.release(key)
        assert ledger.get(key)["status"] == LEDGER_FROZEN

        await dispatcher.reconcile(
            "writer", params, session_id="s1", status="completed", result="manual"
        )
        assert ledger.get(key)["status"] == LEDGER_SETTLED
        assert await dispatcher.dispatch("writer", params, session_id="s1") == "manual"
        assert calls == ["x"]

    asyncio.run(scenario())


def test_dispatcher_reconcile_failed_releases_frozen_ledger(new_control_store):
    store = new_control_store()
    calls = []

    async def slow(value="default"):
        calls.append(value)
        await asyncio.sleep(1)
        return "late"

    _attach_tool_info(slow, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = _make_context()
    dispatcher, ledger, _, _ = _make_ledger_dispatcher(store, slow, service=service)
    params = {"value": "x"}
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    token = service.issue_for_tool("writer", params, context, session_id="s1")

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                timeout=0.02,
                approval_token=token,
                security_context=context,
            )
        assert ledger.get(key)["status"] == LEDGER_FROZEN

        await dispatcher.reconcile(
            "writer",
            params,
            session_id="s1",
            status="failed",
            error=ValueError("verified failure"),
        )
        assert ledger.get(key)["status"] == LEDGER_RELEASED
        # A reconciled-to-released ledger key can be reserved again.
        assert ledger.reserve(key)["status"] == LEDGER_RESERVED
        assert calls == ["x"]

    asyncio.run(scenario())


def test_dispatcher_read_only_tool_does_not_touch_ledger(new_control_store):
    store = new_control_store()
    calls = []

    def reader(value="default"):
        calls.append(value)
        return "read"

    _attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    dispatcher, ledger, idempotency_store, _ = _make_ledger_dispatcher(store, reader)
    params = {"value": "x"}

    result = asyncio.run(dispatcher.dispatch("reader", params, session_id="s1"))

    assert result == "read"
    assert calls == ["x"]
    key = dispatcher._build_idempotency_key("reader", params, "s1")
    assert ledger.get(key) is None
    assert idempotency_store.peek(key)[0] == "completed"


def test_dispatcher_rejected_approval_leaves_ledger_empty(new_control_store):
    store = new_control_store()
    calls = []

    def writer(value="default"):
        calls.append(value)
        return "ok"

    _attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    context = _make_context()
    dispatcher, ledger, idempotency_store, _ = _make_ledger_dispatcher(store, writer)
    params = {"value": "x"}
    key = dispatcher._build_idempotency_key("writer", params, "s1")

    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id="s1", security_context=context
        )
    )

    assert "LA-APPROVAL" in result
    assert calls == []
    assert ledger.get(key) is None
    assert idempotency_store.peek(key)[0] == "missing"
