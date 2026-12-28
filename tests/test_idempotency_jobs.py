"""Tests for unified idempotency key construction in ``submit_job``."""

import os
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

try:
    import fcntl  # noqa: F401
except ImportError:  # pragma: no cover - POSIX-only module, absent on Windows
    import types

    # Test-layer bridge: persistent/storage.py (and maintenance.py) import
    # POSIX-only ``fcntl`` for advisory file locks. These tests run in a single
    # process, so a no-op ``flock`` lets the real store run on Windows without
    # touching production code.
    _fcntl = types.ModuleType("fcntl")
    _fcntl.LOCK_SH = 1
    _fcntl.LOCK_EX = 2
    _fcntl.LOCK_NB = 4
    _fcntl.LOCK_UN = 8

    def _flock(fd, operation):
        return None

    _fcntl.flock = _flock
    sys.modules["fcntl"] = _fcntl

from aegis_agent import (
    BackendCapabilities,
    BackendProbe,
    BackendResult,
    ExecutionService,
    SecurityContext,
)
from aegis_agent.idempotency import (
    IDEMPOTENCY_KEY_VERSION,
    build_idempotency_key,
    hash_tool_params,
)
from aegis_agent.persistent.execution import ExecutionHandle
from aegis_agent.persistent.store import StateConflict
from aegis_agent.security import canonical_digest


@contextmanager
def _windows_private_dir_bridge(root: Path):
    """Let ControlStore exercise its POSIX private-directory check on Windows."""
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


class _HostFixture:
    capabilities = BackendCapabilities(budget_dimensions=("tool_calls",))

    def probe(self):
        return BackendProbe("trusted-host-fixture", "1", self.capabilities)

    async def execute(self, request):
        return BackendResult("fixture")


@pytest.fixture
def job_harness(tmp_path):
    root = tmp_path / "state"
    root.mkdir()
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
    work = tmp_path / "work"
    work.mkdir()
    with _windows_private_dir_bridge(root):
        service = ExecutionService(root, backend_factories={"host": _HostFixture})
        context = SecurityContext(
            user_id="alice",
            tenant_id="acme",
            project_id="demo",
            network_allowed=True,
        )
        handle = service.submit(
            "host-owned task", work, backend="host", security_context=context
        )
    return service, handle, work, root


def test_submit_job_uses_shared_key_builder_and_preserves_conflicts(job_harness):
    service, handle, work, root = job_harness
    argv = [sys.executable, "-c", "pass"]
    job_params = {
        "argv": list(argv),
        "workspace": str(Path(work).resolve()),
        "timeout": 300,
    }

    first = handle.submit_job(
        argv, allow_host_execution=True, idempotency_key="job-key-1"
    )
    duplicate = handle.submit_job(
        list(argv), allow_host_execution=True, idempotency_key="job-key-1"
    )
    assert duplicate["id"] == first["id"]

    with pytest.raises(StateConflict):
        handle.submit_job(
            [sys.executable, "-c", "print(1)"],
            allow_host_execution=True,
            idempotency_key="job-key-1",
        )
    with pytest.raises(StateConflict):
        handle.submit_job(
            argv,
            allow_host_execution=True,
            timeout=301,
            idempotency_key="job-key-1",
        )

    expected_key = build_idempotency_key(
        version=IDEMPOTENCY_KEY_VERSION,
        session_id=handle.id,
        tool_name="submit_job",
        params=job_params,
        explicit_key="job-key-1",
    )
    expected_identity = canonical_digest({"agent": handle.id, "key": expected_key})
    record = handle.store.get("job_submission", expected_identity)
    assert record is not None
    assert record["job_id"] == first["id"]
    assert record["key"] == expected_key
    assert record["fingerprint"] == hash_tool_params(job_params)

    # A reconnected handle (new instance, simulating a restart) returns the
    # same job for the same explicit key and parameters.
    with _windows_private_dir_bridge(root):
        reconnected = ExecutionHandle.connect(handle.id, root=root)
    assert (
        reconnected.submit_job(
            list(argv), allow_host_execution=True, idempotency_key="job-key-1"
        )["id"]
        == first["id"]
    )


def test_submit_job_without_explicit_key_keeps_creating_distinct_jobs(job_harness):
    service, handle, work, root = job_harness
    argv = [sys.executable, "-c", "pass"]

    first = handle.submit_job(argv, allow_host_execution=True)
    second = handle.submit_job(argv, allow_host_execution=True)

    assert first["id"] != second["id"]
    assert list(handle.store.scan("job_submission", handle.id)) == []


def test_submit_job_explicit_key_rejects_changed_timeout(job_harness):
    service, handle, work, root = job_harness
    argv = [sys.executable, "-c", "pass"]

    # Different timeout values are different canonical parameters and conflict
    # under the same explicit key.
    first = handle.submit_job(
        argv, allow_host_execution=True, timeout=300, idempotency_key="key-scope"
    )
    assert (
        handle.submit_job(
            argv, allow_host_execution=True, timeout=300, idempotency_key="key-scope"
        )["id"]
        == first["id"]
    )
    with pytest.raises(StateConflict):
        handle.submit_job(
            argv,
            allow_host_execution=True,
            timeout=300.5,
            idempotency_key="key-scope",
        )