"""Tests for the durable (ControlStore-backed) H2 idempotency store."""

import asyncio
import inspect
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from aegis_agent import AegisAgent
from aegis_agent.idempotency import IdempotencyStore, IdempotencyUnknownError
from aegis_agent.persistent.idempotency import (
    ControlStoreIdempotencyStore,
    IdempotentOperationError,
)
from aegis_agent.persistent.store import ControlStore, StateConflict
from aegis_agent.tools import AsyncToolDispatcher


def _read_only(tool):
    """Annotate a side-effect-free test tool for the H3 side-effect boundary."""
    info = dict(getattr(tool, "tool_info", {}))
    info.setdefault("tool_name", tool.__name__)
    info.setdefault("tool_description", "Side-effect-free test tool.")
    info.setdefault("tool_params", [])
    info["side_effect"] = "read_only"
    tool.tool_info = info
    return tool


@contextmanager
def _windows_private_dir_bridge(root: Path):
    """Let tests exercise the real ControlStore on Windows.

    ControlStore enforces POSIX 0700 directory bits. Windows ``stat()`` always
    reports 0777 for directories and ``chmod()`` only toggles the read-only
    attribute, so that invariant cannot be represented there. Production code is
    untouched; this fixture only presents the private test directory as 0700
    while ControlStore initializes.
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
    """Prefer the system temp directory, falling back to the repo ``data`` dir.

    Restricted sandboxes may allow workspace writes while denying the system temp
    directory; the fallback keeps these tests runnable there as well.
    """
    candidates = [
        Path(tempfile.gettempdir()),
        Path(__file__).resolve().parents[1] / "data",
    ]
    for base in candidates:
        probe = base / ("aegis-agent-tmp-probe-" + uuid4().hex)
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
    root = base / ("aegis-agent-idempotency-" + uuid4().hex)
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


def test_duplicate_dispatch_after_store_reopen_returns_first_result(new_control_store):
    calls = []

    @_read_only
    def compute(value):
        calls.append(value)
        return f"result-{value}-{len(calls)}"

    first_dispatcher = AsyncToolDispatcher(
        {"compute": compute},
        idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
    )
    first = asyncio.run(
        first_dispatcher.dispatch("compute", {"value": 7}, session_id="s1")
    )

    # A fresh ControlStore/idempotency store simulates a process restart.
    reopened_dispatcher = AsyncToolDispatcher(
        {"compute": compute},
        idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
    )
    second = asyncio.run(
        reopened_dispatcher.dispatch("compute", {"value": 7}, session_id="s1")
    )

    assert first == second == "result-7-1"
    assert calls == [7]


def test_concurrent_same_key_on_one_dispatcher_executes_once(new_control_store):
    calls = []

    @_read_only
    async def slow(value):
        calls.append(value)
        await asyncio.sleep(0.05)
        return f"result-{value}"

    dispatcher = AsyncToolDispatcher(
        {"slow": slow},
        idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
    )

    async def scenario():
        return await asyncio.gather(
            *[dispatcher.dispatch("slow", {"value": 7}, session_id="s1") for _ in range(5)]
        )

    results = asyncio.run(scenario())

    assert results == ["result-7"] * 5
    assert calls == [7]


def test_concurrent_same_key_across_store_instances_and_threads(new_control_store):
    calls = []
    lock = threading.Lock()

    @_read_only
    def compute(value):
        with lock:
            calls.append(value)
        time.sleep(0.1)
        return f"result-{value}"

    count = 4
    dispatchers = [
        AsyncToolDispatcher(
            {"compute": compute},
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        for _ in range(count)
    ]
    barrier = threading.Barrier(count)
    results = [None] * count
    errors = []

    def run(index):
        try:
            barrier.wait(timeout=5)
            results[index] = asyncio.run(
                dispatchers[index].dispatch("compute", {"value": 3}, session_id="shared")
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors, errors
    assert all(not thread.is_alive() for thread in threads)
    assert results == ["result-3"] * count
    assert calls == [3]


def test_terminal_failure_is_cached_across_instances(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        first = await store_a.get_or_reserve("key-fail")
        assert first.owner is True
        assert first.result is None and first.error is None
        await store_a.fail("key-fail", ValueError("boom"))

        second = await store_b.get_or_reserve("key-fail")
        assert second.owner is False
        assert isinstance(second.error, ValueError)
        assert str(second.error) == "boom"
        assert second.result is None

        # Terminal records ignore a late complete/fail, matching the in-memory store.
        await store_b.complete("key-fail", "late-result")
        third = await store_b.get_or_reserve("key-fail")
        assert isinstance(third.error, ValueError)
        assert str(third.error) == "boom"

    asyncio.run(scenario())


def test_custom_exception_replays_as_idempotent_operation_error(new_control_store):
    class CustomToolError(Exception):
        pass

    store = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store.get_or_reserve("key-custom")).owner is True
        await store.fail("key-custom", CustomToolError("weird failure"))
        outcome = await store.get_or_reserve("key-custom")
        assert outcome.owner is False
        assert type(outcome.error) is IdempotentOperationError
        assert outcome.error.error_type == "CustomToolError"
        assert outcome.error.error_message == "weird failure"

    asyncio.run(scenario())


def test_release_lets_waiter_take_over_and_fences_stale_owner(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        first = await store_a.get_or_reserve("key-release")
        assert first.owner is True
        waiter = asyncio.create_task(store_b.get_or_reserve("key-release"))
        await asyncio.sleep(0.05)
        assert not waiter.done()

        await store_a.release("key-release")
        second = await asyncio.wait_for(waiter, 2)
        assert second.owner is True

        # The previous owner lost its reservation and must not overwrite results.
        with pytest.raises(StateConflict):
            await store_a.complete("key-release", "stale")

        await store_b.complete("key-release", "from-b")
        third = await store_a.get_or_reserve("key-release")
        assert third.owner is False and third.result == "from-b"

    asyncio.run(scenario())


def test_reused_key_with_different_fingerprint_raises_state_conflict(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        first = await store_a.get_or_reserve("key-fp", fingerprint="fp-one")
        assert first.owner is True
        await store_a.complete("key-fp", "cached")

        same = await store_b.get_or_reserve("key-fp", fingerprint="fp-one")
        assert same.owner is False and same.result == "cached"
        with pytest.raises(StateConflict):
            await store_b.get_or_reserve("key-fp", fingerprint="fp-two")

    asyncio.run(scenario())


def test_scope_namespaces_keys_inside_one_control_store(new_control_store):
    control = new_control_store()
    store_a = ControlStoreIdempotencyStore(control, scope="agent-a")
    store_b = ControlStoreIdempotencyStore(control, scope="agent-b")

    async def scenario():
        a = await store_a.get_or_reserve("shared-key")
        b = await store_b.get_or_reserve("shared-key")
        assert a.owner is True and b.owner is True
        await store_a.complete("shared-key", "A")
        await store_b.complete("shared-key", "B")
        assert (await store_a.get_or_reserve("shared-key")).result == "A"
        assert (await store_b.get_or_reserve("shared-key")).result == "B"

    asyncio.run(scenario())


def test_expired_lease_goes_unknown_with_owner_fencing(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)
    store_b = ControlStoreIdempotencyStore(new_control_store(), lease_seconds=0.05)

    async def scenario():
        first = await store_a.get_or_reserve("key-lease")
        assert first.owner is True
        await asyncio.sleep(0.08)
        with pytest.raises(IdempotencyUnknownError):
            await store_b.get_or_reserve("key-lease")

        with pytest.raises(StateConflict):
            await store_a.complete("key-lease", "stale")

        await store_b.reconcile("key-lease", status="completed", result="fresh")
        third = await store_a.get_or_reserve("key-lease")
        assert third.owner is False and third.result == "fresh"

    asyncio.run(scenario())


def test_pending_reservation_without_lease_is_not_stolen(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store_a.get_or_reserve("key-stuck")).owner is True
        waiter = asyncio.create_task(store_b.get_or_reserve("key-stuck"))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        await store_a.release("key-stuck")
        after_release = await store_b.get_or_reserve("key-stuck")
        assert after_release.owner is True
        await store_b.complete("key-stuck", "after-release")

    asyncio.run(scenario())


def test_oversized_result_becomes_terminal_failure_instead_of_hanging(new_control_store):
    store = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store.get_or_reserve("key-big")).owner is True
        with pytest.raises(ValueError):
            await store.complete("key-big", "x" * (2 * 1024 * 1024 + 10))
        outcome = await store.get_or_reserve("key-big")
        assert outcome.owner is False
        assert isinstance(outcome.error, ValueError)
        assert "2 MiB" in str(outcome.error)

    asyncio.run(scenario())


def test_unserializable_result_is_cached_as_terminal_failure(new_control_store):
    store = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store.get_or_reserve("key-set")).owner is True
        with pytest.raises(TypeError):
            await store.complete("key-set", {1, 2})
        outcome = await store.get_or_reserve("key-set")
        assert outcome.owner is False
        assert isinstance(outcome.error, TypeError)

    asyncio.run(scenario())


def test_release_never_removes_terminal_result(new_control_store):
    store = ControlStoreIdempotencyStore(new_control_store())
    result = {"text": "完成", "values": [1, 2]}

    async def scenario():
        assert (await store.get_or_reserve("key-done")).owner is True
        await store.complete("key-done", result)
        await store.release("key-done")
        again = await store.get_or_reserve("key-done")
        assert again.owner is False
        assert again.result == result

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scope": ""},
        {"scope": "x" * 257},
        {"scope": 1},
        {"poll_interval": 0},
        {"poll_interval": -1},
        {"poll_interval": True},
        {"poll_interval": float("inf")},
        {"lease_seconds": 0},
        {"lease_seconds": float("nan")},
    ],
)
def test_invalid_store_options_are_rejected(new_control_store, kwargs):
    with pytest.raises(ValueError):
        ControlStoreIdempotencyStore(new_control_store(), **kwargs)


def test_invalid_key_fingerprint_and_error_are_rejected(new_control_store):
    store = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        with pytest.raises(ValueError):
            await store.get_or_reserve("")
        with pytest.raises(ValueError):
            await store.get_or_reserve(123)
        with pytest.raises(ValueError):
            await store.get_or_reserve("key", fingerprint="")
        with pytest.raises(TypeError):
            await store.fail("key", "not-an-exception")

    asyncio.run(scenario())


def test_aegis_agent_uses_injected_durable_store_across_instances(new_control_store):
    calls = []

    def counter():
        calls.append(1)
        return f"run-{len(calls)}"

    counter.tool_info = {
        "tool_name": "counter",
        "tool_description": "Count invocations.",
        "tool_params": [],
        "side_effect": "read_only",
    }

    class Completions:
        def __init__(self):
            self.requests = []

        def create(self, **kwargs):
            self.requests.append(kwargs)
            if len(self.requests) == 1:
                tool_call = SimpleNamespace(
                    id="call-1",
                    function=SimpleNamespace(name="counter", arguments=json.dumps({})),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))]
            )

    def run_agent(session_id):
        agent = AegisAgent(
            model="test-model",
            api_key="test-key",
            auto_discover_skills=False,
            tools=[counter],
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        assert agent.run("go", session_id=session_id) == "done"

    run_agent("persisted-session")
    run_agent("persisted-session")
    assert calls == [1]


def test_control_store_idempotency_store_implements_full_interface(new_control_store):
    assert issubclass(ControlStoreIdempotencyStore, IdempotencyStore)
    assert not inspect.isabstract(ControlStoreIdempotencyStore)
    store = ControlStoreIdempotencyStore(new_control_store())
    assert isinstance(store, IdempotencyStore)
    for name in (
        "get_or_reserve",
        "complete",
        "fail",
        "release",
        "mark_unknown",
        "reconcile",
    ):
        assert callable(getattr(store, name))


def test_dispatcher_injected_persistent_store_returns_first_result_after_restart(
    new_control_store,
):
    calls = []

    @_read_only
    def compute(value):
        calls.append(value)
        return f"result-{value}-{len(calls)}"

    async def scenario():
        first_dispatcher = AsyncToolDispatcher(
            {"compute": compute},
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        first = await first_dispatcher.dispatch(
            "compute", {"value": 8}, session_id="restart-session"
        )

        # Fresh dispatcher + fresh ControlStore simulate a process restart.
        restarted_dispatcher = AsyncToolDispatcher(
            {"compute": compute},
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        second = await restarted_dispatcher.dispatch(
            "compute", {"value": 8}, session_id="restart-session"
        )
        return first, second

    first, second = asyncio.run(scenario())
    assert first == second == "result-8-1"
    assert calls == [8]


def test_dispatcher_timeout_unknown_reconciles_across_restart(new_control_store):
    calls = []

    @_read_only
    async def slow(value):
        calls.append(value)
        await asyncio.sleep(1)
        return f"late-{value}"

    async def scenario():
        first_dispatcher = AsyncToolDispatcher(
            {"slow": slow},
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        with pytest.raises(IdempotencyUnknownError):
            await first_dispatcher.dispatch(
                "slow", {"value": 5}, session_id="s", timeout=0.02
            )

        restarted_dispatcher = AsyncToolDispatcher(
            {"slow": slow},
            idempotency_store=ControlStoreIdempotencyStore(new_control_store()),
        )
        with pytest.raises(IdempotencyUnknownError):
            await restarted_dispatcher.dispatch("slow", {"value": 5}, session_id="s")
        assert calls == [5]

        await restarted_dispatcher.reconcile(
            "slow",
            {"value": 5},
            session_id="s",
            status="completed",
            result="verified-result",
        )
        assert (
            await first_dispatcher.dispatch("slow", {"value": 5}, session_id="s")
            == "verified-result"
        )
        assert (
            await restarted_dispatcher.dispatch("slow", {"value": 5}, session_id="s")
            == "verified-result"
        )
        assert calls == [5]

    asyncio.run(scenario())


def test_unknown_outcome_reconciles_to_completed_across_store_instances(
    new_control_store,
):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        first = await store_a.get_or_reserve("key-unknown")
        assert first.owner is True
        await store_a.mark_unknown("key-unknown", "worker crashed")

        second = await store_b.get_or_reserve("key-unknown")
        assert second.owner is False
        assert second.unknown is True
        assert isinstance(second.error, IdempotencyUnknownError)
        assert "worker crashed" in str(second.error)

        await store_b.reconcile(
            "key-unknown", status="completed", result={"ok": True}
        )
        third = await store_a.get_or_reserve("key-unknown")
        assert third.owner is False
        assert third.unknown is False
        assert third.result == {"ok": True}
        assert third.error is None

    asyncio.run(scenario())


def test_unknown_reconciles_to_failed_and_replays_failure(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store_a.get_or_reserve("key-unknown-fail")).owner is True
        await store_b.mark_unknown("key-unknown-fail", "runner lost")
        unknown = await store_a.get_or_reserve("key-unknown-fail")
        assert unknown.owner is False and unknown.unknown is True

        await store_b.reconcile(
            "key-unknown-fail",
            status="failed",
            error=ValueError("confirmed failure"),
        )
        failed = await store_a.get_or_reserve("key-unknown-fail")
        assert failed.owner is False
        assert failed.unknown is False
        assert isinstance(failed.error, ValueError)
        assert str(failed.error) == "confirmed failure"
        assert failed.result is None

        with pytest.raises(StateConflict):
            await store_a.reconcile(
                "key-unknown-fail", status="completed", result="late"
            )
        with pytest.raises(StateConflict):
            await store_a.mark_unknown("key-unknown-fail")
        with pytest.raises(KeyError):
            await store_a.reconcile("missing-key", status="completed", result=1)
        with pytest.raises(ValueError):
            await store_a.reconcile("key-unknown-fail", status="bogus")
        with pytest.raises(TypeError):
            await store_a.reconcile(
                "key-unknown-fail", status="failed", error="not-an-exception"
            )

        # release must never remove an unknown record.
        assert (await store_a.get_or_reserve("key-unknown-release")).owner is True
        await store_a.mark_unknown("key-unknown-release", "stuck")
        await store_a.release("key-unknown-release")
        after_release = await store_b.get_or_reserve("key-unknown-release")
        assert after_release.owner is False and after_release.unknown is True

    asyncio.run(scenario())


def test_stale_pending_can_be_marked_unknown_and_reconciled_after_crash(
    new_control_store,
):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store_a.get_or_reserve("key-crash")).owner is True
        assert store_b.unknown_keys() == []

        # A recovery process marks the stale pending reservation unknown after
        # the original owner crashed without committing a terminal state.
        await store_b.mark_unknown("key-crash", "process crashed before commit")
        assert store_b.unknown_keys() == ["key-crash"]

        stuck = await store_a.get_or_reserve("key-crash")
        assert stuck.owner is False and stuck.unknown is True
        with pytest.raises(StateConflict):
            await store_a.complete("key-crash", "stale result")

        await store_b.reconcile_completed("key-crash", {"answer": 42})
        assert store_b.unknown_keys() == []
        final = await store_a.get_or_reserve("key-crash")
        assert final.owner is False
        assert final.unknown is False
        assert final.result == {"answer": 42}

    asyncio.run(scenario())


def test_mark_unknown_and_reconcile_reject_terminal_and_invalid_inputs(
    new_control_store,
):
    store = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        with pytest.raises(KeyError):
            await store.mark_unknown("missing-key", "no record")
        with pytest.raises(TypeError):
            await store.mark_unknown("missing-key", 123)

        assert (await store.get_or_reserve("key-done")).owner is True
        await store.complete("key-done", "done")
        with pytest.raises(StateConflict):
            await store.mark_unknown("key-done", "cannot override")
        with pytest.raises(StateConflict):
            await store.reconcile("key-done", status="completed", result="other")

        assert (await store.get_or_reserve("key-unknown-invalid")).owner is True
        await store.mark_unknown("key-unknown-invalid", "unknown")
        with pytest.raises(ValueError):
            await store.reconcile("key-unknown-invalid", status="completed", result=1, error=ValueError("x"))
        with pytest.raises(ValueError):
            await store.reconcile("key-unknown-invalid", status="unknown")

        # An unserializable completed result leaves the record unknown.
        with pytest.raises(TypeError):
            await store.reconcile("key-unknown-invalid", status="completed", result={1, 2})
        still_unknown = await store.get_or_reserve("key-unknown-invalid")
        assert still_unknown.unknown is True

    asyncio.run(scenario())