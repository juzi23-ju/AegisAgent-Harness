"""Regression tests for R5 idempotency release ownership fencing."""

import asyncio
import os
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
from aegis_agent.persistent.store import ControlStore, StateConflict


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
    root = base / ("aegis-agent-r5-fixes-" + uuid4().hex)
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


def test_non_owner_release_raises_conflict_and_preserves_reservation(
    new_control_store,
):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())
    store_c = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        first = await store_a.get_or_reserve("key-r5-owner")
        assert first.owner is True

        with pytest.raises(StateConflict):
            await store_b.release("key-r5-owner")

        # C must not become owner while A's reservation is still pending.
        waiter = asyncio.create_task(store_c.get_or_reserve("key-r5-owner"))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        assert store_c.peek("key-r5-owner")[0] == "pending"
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        # B's rejected release deleted nothing, so A can still complete.
        await store_a.complete("key-r5-owner", "from-a")
        final = await store_c.get_or_reserve("key-r5-owner")
        assert final.owner is False
        assert final.result == "from-a"

    asyncio.run(scenario())


def test_owner_release_still_lets_waiter_take_over(new_control_store):
    store_a = ControlStoreIdempotencyStore(new_control_store())
    store_b = ControlStoreIdempotencyStore(new_control_store())

    async def scenario():
        assert (await store_a.get_or_reserve("key-r5-release")).owner is True
        waiter = asyncio.create_task(store_b.get_or_reserve("key-r5-release"))
        await asyncio.sleep(0.05)
        assert not waiter.done()

        await store_a.release("key-r5-release")
        second = await asyncio.wait_for(waiter, 2)
        assert second.owner is True

        await store_b.complete("key-r5-release", "from-b")
        third = await store_a.get_or_reserve("key-r5-release")
        assert third.owner is False
        assert third.result == "from-b"

    asyncio.run(scenario())