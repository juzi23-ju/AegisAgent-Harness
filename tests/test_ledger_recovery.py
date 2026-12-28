"""H6 stage-1 ledger write-failure recovery tests.

Faults are injected into a real durable ``MinimalLedger`` through a thin
wrapper, so durable ControlStore state, H2 idempotency recovery, ledger
convergence, and process-restart behavior are exercised without real sleeps or
network calls.

Scenarios follow the brief's three recovery classes:
- not executed: reserve fail-closed / explicit tool failure + release failure;
- already succeeded: settle failure after the side effect;
- outcome unknown: timeout/freeze failure.
All scenarios assert that a pending H2 key converges, unknown is never
auto-retried, and duplicate side effects stay at 0.
"""

import asyncio
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
from aegis_agent.persistent.ledger import (
    LEDGER_RELEASED,
    LEDGER_RESERVED,
    LEDGER_SETTLED,
    MinimalLedger,
)
from aegis_agent.persistent.store import ControlStore
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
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
        probe = base / ("aegis-agent-ledger-recovery-probe-" + uuid4().hex)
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
    root = base / ("aegis-agent-ledger-recovery-" + uuid4().hex)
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


class FaultyMinimalLedger(MinimalLedger):
    """Real durable ledger with configurable failing writes (one-shot each)."""

    def __init__(
        self,
        store,
        *,
        fail_reserve=0,
        fail_settle=0,
        fail_release=0,
        fail_freeze=0,
        fail_reconcile=0,
    ):
        super().__init__(store)
        self._fail_reserve = fail_reserve
        self._fail_settle = fail_settle
        self._fail_release = fail_release
        self._fail_freeze = fail_freeze
        self._fail_reconcile = fail_reconcile
        self.reserve_attempts = []
        self.settle_attempts = []
        self.release_attempts = []
        self.freeze_attempts = []
        self.reconcile_attempts = []

    def reserve(self, key):
        self.reserve_attempts.append(key)
        if self._fail_reserve:
            self._fail_reserve -= 1
            raise OSError("injected ledger reserve write failure")
        return super().reserve(key)

    def settle(self, key):
        self.settle_attempts.append(key)
        if self._fail_settle:
            self._fail_settle -= 1
            raise OSError("injected ledger settle write failure")
        return super().settle(key)

    def release(self, key):
        self.release_attempts.append(key)
        if self._fail_release:
            self._fail_release -= 1
            raise OSError("injected ledger release write failure")
        return super().release(key)

    def freeze(self, key, *, reason=None):
        self.freeze_attempts.append((key, reason))
        if self._fail_freeze:
            self._fail_freeze -= 1
            raise OSError("injected ledger freeze write failure")
        return super().freeze(key, reason=reason)

    def reconcile(self, key, status=None, *, outcome=None, reason=None):
        requested = status if status is not None else outcome
        self.reconcile_attempts.append((key, requested))
        if self._fail_reconcile:
            self._fail_reconcile -= 1
            raise OSError("injected ledger reconcile write failure")
        return super().reconcile(key, status=status, outcome=outcome, reason=reason)


def attach_tool_info(func, name, *, side_effect=SIDE_EFFECT_WRITE):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": False,
            }
        ],
        "side_effect": side_effect,
    }
    return func


def make_security_context(*, allowed=("tool.writer",)):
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


def make_dispatcher(store, *tools, ledger=None):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    service = ApprovalService()
    resolved_ledger = ledger if ledger is not None else MinimalLedger(store)
    idempotency_store = ControlStoreIdempotencyStore(store)
    dispatcher = AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        idempotency_store=idempotency_store,
        ledger=resolved_ledger,
        approval_verifier=service.verifier(),
    )
    return dispatcher, resolved_ledger, idempotency_store, service


def issue_token(service, context, session, params, tool_name="writer"):
    return service.issue_for_tool(
        tool_name, params, context, session_id=session
    )


def _crash_after_external_commit(root, receipt_path):
    def writer(value="default"):
        with closing(sqlite3.connect(receipt_path)) as external, external:
            external.execute("INSERT INTO receipts (value) VALUES (?)", (value,))
        os._exit(42)

    root = Path(root)
    with _windows_private_dir_bridge(root):
        store = ControlStore(root)
    dispatcher, _, _, service = make_dispatcher(store, attach_tool_info(writer, "writer"))
    context = make_security_context()
    params = {"value": "external-write"}
    asyncio.run(dispatcher.dispatch(
        "writer", params, session_id="crash-after-commit", security_context=context,
        approval_token=issue_token(service, context, "crash-after-commit", params),
    ))


def test_reconcile_after_process_exits_following_external_commit(new_control_store):
    store = new_control_store()
    receipt_path = store.root / "external.sqlite3"
    with closing(sqlite3.connect(receipt_path)) as external, external:
        external.execute("CREATE TABLE receipts (value TEXT NOT NULL)")

    child = subprocess.run(
        [sys.executable, "-c", "import sys; from tests.test_ledger_recovery import "
         "_crash_after_external_commit; _crash_after_external_commit(*sys.argv[1:])",
         str(store.root), str(receipt_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert child.returncode == 42, child.stdout + child.stderr

    def writer(value="default"):
        pytest.fail(f"Replayed an uncertain external write: {value}")

    dispatcher, ledger, idem, service = make_dispatcher(
        new_control_store(), attach_tool_info(writer, "writer"),
    )
    session = "crash-after-commit"
    params = {"value": "external-write"}
    key = dispatcher._build_idempotency_key("writer", params, session)
    assert idem.peek(key)[0] == "pending"
    assert ledger.get(key)["status"] == LEDGER_RESERVED

    # Recovery owns this reservation after confirming the child has exited.
    asyncio.run(dispatcher.mark_unknown("writer", params, session_id=session,
                                       reason="tool process exited before recording its result"))
    assert idem.peek(key)[0] == "unknown"
    context = make_security_context()
    token = issue_token(service, context, session, params)

    async def replay():
        return await dispatcher.dispatch("writer", params, session_id=session,
                                         security_context=context, approval_token=token)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(replay())
    assert token.consumed_at is None

    with closing(sqlite3.connect(receipt_path)) as external:
        receipts = external.execute("SELECT value FROM receipts").fetchall()
    assert receipts == [(params["value"],)]
    receipt = receipts[0][0]
    asyncio.run(dispatcher.reconcile("writer", params, session_id=session,
                                    status="completed", result=receipt))
    assert idem.peek(key)[0] == "completed"
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert asyncio.run(replay()) == receipt


def test_release_failure_marks_h2_unknown_and_reconcile_failed_converges(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        raise ValueError("explicit tool failure before any side effect")

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_release=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-release-fail"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(OSError, match="injected ledger release write failure"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )

    # Not executed: the tool raised explicitly and no side effect was recorded,
    # but the ledger release write failed so H2 moves to unknown (not pending).
    assert calls == ["x"]
    assert effects == []
    assert ledger.release_attempts == [key]
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    status, outcome = idempotency_store.peek(key)
    assert status == "unknown"
    assert outcome is not None and outcome.unknown is True
    assert "ledger release failed" in outcome.error.reason

    # Next same-key caller (even with a fresh token) must not wait or rerun.
    fresh_token = issue_token(service, context, session, params)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == []
    assert fresh_token.consumed_at is None

    # Simulate restart: a new ControlStore/dispatcher sees the durable unknown
    # record and reconciles it to failed -> ledger released.
    store_b = new_control_store()
    dispatcher_b, ledger_b, idempotency_store_b, _ = make_dispatcher(store_b, writer)
    assert idempotency_store_b.peek(key)[0] == "unknown"

    restart_token = issue_token(service, context, session, params)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher_b.dispatch(
                "writer", params, session_id=session,
                approval_token=restart_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == []
    assert restart_token.consumed_at is None

    asyncio.run(
        dispatcher_b.reconcile(
            "writer", params, session_id=session,
            status="failed", error=ValueError("verified not executed"),
        )
    )
    assert ledger_b.get(key)["status"] == LEDGER_RELEASED
    assert idempotency_store_b.peek(key)[0] == "failed"

    replay_token = issue_token(service, context, session, params)
    with pytest.raises(ValueError, match="verified not executed"):
        asyncio.run(
            dispatcher_b.dispatch(
                "writer", params, session_id=session,
                approval_token=replay_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == []
    assert replay_token.consumed_at is None
    assert max(0, len(effects) - 0) == 0


def test_settle_failure_marks_h2_unknown_and_reconcile_completed_converges(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_settle=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-settle-fail"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(OSError, match="injected ledger settle write failure"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )

    # Already succeeded: the side effect happened exactly once, the ledger
    # remained reserved, and H2 is unknown for reconciliation (not pending).
    assert calls == ["x"]
    assert effects == ["x"]
    assert ledger.settle_attempts == [key]
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"

    fresh_token = issue_token(service, context, session, params)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == ["x"]
    assert fresh_token.consumed_at is None

    # Restart and reconcile to completed: H2 stores the result, ledger settles,
    # and replay returns the cached result without re-executing the side effect.
    store_b = new_control_store()
    dispatcher_b, ledger_b, idempotency_store_b, _ = make_dispatcher(store_b, writer)
    assert idempotency_store_b.peek(key)[0] == "unknown"

    asyncio.run(
        dispatcher_b.reconcile(
            "writer", params, session_id=session,
            status="completed", result="written",
        )
    )
    assert ledger_b.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store_b.peek(key)[0] == "completed"

    replay_token = issue_token(service, context, session, params)
    replay = asyncio.run(
        dispatcher_b.dispatch(
            "writer", params, session_id=session,
            approval_token=replay_token, security_context=context,
        )
    )
    assert replay == "written"
    assert calls == ["x"]
    assert effects == ["x"]
    assert max(0, len(effects) - 1) == 0


def test_freeze_failure_unknown_authoritative_and_reconcile_completed_converges(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_freeze=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-freeze-fail-completed"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )

    assert calls == ["x"]
    assert effects == ["x"]
    assert len(ledger.freeze_attempts) == 1
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"

    fresh_token = issue_token(service, context, session, params)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == ["x"]
    assert fresh_token.consumed_at is None

    # Reconciliation converges a reserved hold directly even though freeze
    # failed during execution.
    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="completed", result="written",
        )
    )
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store.peek(key)[0] == "completed"
    assert asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session)
    ) == "written"
    assert calls == ["x"]
    assert effects == ["x"]
    assert max(0, len(effects) - 1) == 0


def test_freeze_failure_reconcile_failed_releases_ledger_without_rerun(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_freeze=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-freeze-fail-failed"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"

    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="failed", error=ValueError("confirmed failed"),
        )
    )
    assert ledger.get(key)["status"] == LEDGER_RELEASED
    assert idempotency_store.peek(key)[0] == "failed"

    replay_token = issue_token(service, context, session, params)
    with pytest.raises(ValueError, match="confirmed failed"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=replay_token, security_context=context,
            )
        )
    assert calls == ["x"]
    assert effects == ["x"]
    assert replay_token.consumed_at is None
    assert max(0, len(effects) - 1) == 0


def test_reserve_failure_fails_closed_and_retry_executes_once(new_control_store):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_reserve=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-reserve-fail"
    key = dispatcher._build_idempotency_key("writer", params, session)
    first_token = issue_token(service, context, session, params)

    with pytest.raises(OSError, match="injected ledger reserve write failure"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=first_token, security_context=context,
            )
        )

    # Not executed: fail-closed and the H2 pending reservation is released, so
    # a fresh token can retry and execute exactly once.
    assert calls == []
    assert effects == []
    assert ledger.reserve_attempts == [key]
    assert ledger.get(key) is None
    assert idempotency_store.peek(key)[0] == "missing"
    assert first_token.consumed_at is not None

    second_token = issue_token(service, context, session, params)
    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id=session,
            approval_token=second_token, security_context=context,
        )
    )
    assert result == "written"
    assert calls == ["x"]
    assert effects == ["x"]
    assert ledger.reserve_attempts == [key, key]
    assert ledger.settle_attempts == [key]
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store.peek(key)[0] == "completed"
    assert max(0, len(effects) - 1) == 0


def test_ledger_failure_during_reconcile_keeps_h2_unknown_for_retry(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer")
    # freeze fails during execution -> ledger stays reserved; the first
    # reconcile attempt then fails at settle -> H2 must stay unknown.
    ledger = FaultyMinimalLedger(store, fail_freeze=1, fail_settle=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-reconcile-retry"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"

    with pytest.raises(OSError, match="injected ledger settle write failure"):
        asyncio.run(
            dispatcher.reconcile(
                "writer", params, session_id=session,
                status="completed", result="written",
            )
        )
    # Ledger-first reconciliation preserved H2 unknown so the call can be retried.
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"
    assert ledger.settle_attempts == [key]

    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="completed", result="written",
        )
    )
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store.peek(key)[0] == "completed"
    assert asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session)
    ) == "written"
    assert calls == ["x"]
    assert effects == ["x"]
    assert max(0, len(effects) - 1) == 0


def test_concurrent_waiter_recovers_from_release_failure_without_duplicate(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []
    holder = {}

    async def writer(value="default"):
        calls.append(value)
        holder["started"].set()
        await holder["proceed"].wait()
        raise ValueError("explicit failure after waiting")

    attach_tool_info(writer, "writer")
    ledger = FaultyMinimalLedger(store, fail_release=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-waiter-release-fail"
    key = dispatcher._build_idempotency_key("writer", params, session)
    tokens = [issue_token(service, context, session, params) for _ in range(2)]

    async def scenario():
        holder["started"] = asyncio.Event()
        holder["proceed"] = asyncio.Event()
        first = asyncio.create_task(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=tokens[0], security_context=context,
            )
        )
        await holder["started"].wait()
        second = asyncio.create_task(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=tokens[1], security_context=context,
            )
        )
        # Let the second caller reach the pending wait before unblocking the tool.
        await asyncio.sleep(0.03)
        holder["proceed"].set()
        return await asyncio.gather(first, second, return_exceptions=True)

    results = asyncio.run(scenario())
    errors = [item for item in results if isinstance(item, BaseException)]
    assert len(errors) == 2
    assert any(
        isinstance(exc, OSError) and "release write failure" in str(exc)
        for exc in errors
    )
    assert any(isinstance(exc, IdempotencyUnknownError) for exc in errors)

    assert calls == ["x"]
    assert effects == []
    assert tokens[0].consumed_at is not None
    assert ledger.get(key)["status"] == LEDGER_RESERVED
    assert idempotency_store.peek(key)[0] == "unknown"

    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="failed", error=ValueError("verified not executed"),
        )
    )
    assert ledger.get(key)["status"] == LEDGER_RELEASED
    assert idempotency_store.peek(key)[0] == "failed"
    assert calls == ["x"]
    assert effects == []
    assert max(0, len(effects) - 0) == 0


def test_ledger_reconcile_write_failure_leaves_h2_unknown_and_retry_converges(
    new_control_store,
):
    store = new_control_store()
    calls = []
    effects = []

    def writer(value="default"):
        calls.append(value)
        effects.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer")
    # Freeze succeeds during execution; the first reconcile write then fails.
    ledger = FaultyMinimalLedger(store, fail_reconcile=1)
    dispatcher, ledger, idempotency_store, service = make_dispatcher(
        store, writer, ledger=ledger
    )
    context = make_security_context()
    params = {"value": "x"}
    session = "h6-reconcile-fail"
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = issue_token(service, context, session, params)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    assert ledger.get(key)["status"] == "frozen"
    assert idempotency_store.peek(key)[0] == "unknown"

    with pytest.raises(OSError, match="injected ledger reconcile write failure"):
        asyncio.run(
            dispatcher.reconcile(
                "writer", params, session_id=session,
                status="completed", result="written",
            )
        )
    # The H2 record is still unknown, so reconciliation can be retried.
    assert ledger.get(key)["status"] == "frozen"
    assert idempotency_store.peek(key)[0] == "unknown"
    assert len(ledger.reconcile_attempts) == 1

    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="completed", result="written",
        )
    )
    assert ledger.get(key)["status"] == LEDGER_SETTLED
    assert idempotency_store.peek(key)[0] == "completed"
    assert asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session)
    ) == "written"
    assert calls == ["x"]
    assert effects == ["x"]
    assert max(0, len(effects) - 1) == 0
