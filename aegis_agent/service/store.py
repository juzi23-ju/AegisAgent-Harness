"""SQLite persistence for service runs."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from ..sqlite_retry import retry_sqlite_init
from .models import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_EXPIRED,
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_REJECTED,
    EVENT_SCHEMA_VERSION,
    ApprovalConflictError,
    ApprovalNotFoundError,
    ApprovalRecord,
    EventCursorError,
    IdempotencyConflictError,
    RunEvent,
    RunLimitExceededError,
    RunRecord,
    RunStatus,
    json_dumps,
    json_loads,
    normalize_approval_decision,
    utc_now,
)

RESTART_UNKNOWN_ERROR = (
    "interrupted by service restart while running; outcome unknown; "
    "automatic replay disabled"
)
STALE_HEARTBEAT_ERROR = (
    "heartbeat expired or missing while running; outcome unknown; "
    "automatic replay disabled"
)
# Recovery threshold for running rows owned by another service instance.
# Override with AEGIS_RUN_HEARTBEAT_TTL (seconds); default 60s gives
# roughly three missed heartbeats before another instance may reconcile a run.
DEFAULT_HEARTBEAT_TTL_SECONDS = 60.0
_DEFAULT_CANCEL_ERROR = "cancelled by request"
_TERMINAL_RUN_STATUS_VALUES = frozenset(
    {
        RunStatus.SUCCEEDED.value,
        RunStatus.FAILED.value,
        RunStatus.CANCELLED.value,
        RunStatus.UNKNOWN.value,
    }
)


def _parse_iso_utc(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""

    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)

_TABLES_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT,
    status TEXT NOT NULL,
    input TEXT NOT NULL,
    result TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    owner TEXT,
    instance_id TEXT,
    heartbeat_at TEXT,
    cancel_requested_at TEXT,
    cancel_reason TEXT
);

CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    schema_version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS approvals (
    run_id TEXT NOT NULL,
    approval_id TEXT NOT NULL,
    status TEXT NOT NULL,
    request TEXT NOT NULL,
    decision TEXT,
    result TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    PRIMARY KEY (run_id, approval_id)
);
"""

_INDEX_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
CREATE INDEX IF NOT EXISTS idx_runs_owner_created_at ON runs(owner, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_owner_idempotency
    ON runs(owner, idempotency_key);
CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_approvals_run_status ON approvals(run_id, status);
"""

_RUNS_MIGRATED_TABLE = """
CREATE TABLE runs_migrated (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT,
    status TEXT NOT NULL,
    input TEXT NOT NULL,
    result TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    owner TEXT,
    instance_id TEXT,
    heartbeat_at TEXT,
    cancel_requested_at TEXT,
    cancel_reason TEXT
)
"""

_RUNS_MIGRATED_COLUMNS = (
    "id, idempotency_key, status, input, result, error, created_at, "
    "updated_at, started_at, finished_at, owner, instance_id, heartbeat_at, "
    "cancel_requested_at, cancel_reason"
)


def _normalize_key(idempotency_key: str | None) -> str | None:
    if idempotency_key is None:
        return None
    key = str(idempotency_key).strip()
    return key or None


def _canonical_input(value: Any) -> str:
    """Return a stable representation for checking same-input idempotency reuse."""

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    except TypeError:
        # Mixed non-string mapping keys cannot be sorted; fall back to the
        # normal stable serializer.
        try:
            return json.dumps(
                value, ensure_ascii=False, separators=(",", ":"), default=str
            )
        except (TypeError, ValueError):
            return str(value)


def _inputs_equal(stored_input: Any, incoming_input: Any) -> bool:
    return _canonical_input(stored_input) == _canonical_input(incoming_input)


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.fromtimestamp(float(text), tz=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_limit(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")


def _normalize_heartbeat_ttl(heartbeat_ttl: float | None) -> float:
    if heartbeat_ttl is None:
        return DEFAULT_HEARTBEAT_TTL_SECONDS
    if (
            isinstance(heartbeat_ttl, bool)
            or not isinstance(heartbeat_ttl, (int, float))
            or not math.isfinite(float(heartbeat_ttl))
            or float(heartbeat_ttl) <= 0
    ):
        raise ValueError("heartbeat_ttl must be a positive finite number")
    return float(heartbeat_ttl)


def _normalize_utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


class SQLiteRunStore:
    """Small thread-safe SQLite run store.

    A single connection guarded by an ``RLock`` is shared by the API and the
    service worker threads.  Public state transitions are conditional SQL
    updates so concurrent cancellation/claiming cannot overwrite each other.
    """

    def __init__(self, path: str | Path = ":memory:", *, event_buffer_size: int = 1000, event_notifier=None, storage_quota=None):
        if isinstance(event_buffer_size, bool) or not isinstance(event_buffer_size, int):
            raise ValueError("event_buffer_size must be a positive integer")
        if event_buffer_size < 1:
            raise ValueError("event_buffer_size must be at least 1")
        self.event_buffer_size = event_buffer_size
        self.path = str(path)
        self.storage_quota = storage_quota
        if storage_quota is not None and self.path == ':memory:':
            raise ValueError('shared storage quota requires a file database')
        from .notifications import notifier_for
        key = str(Path(self.path).resolve()) if self.path != ':memory:' else object()
        self.event_notifier = event_notifier or notifier_for(key)
        self._owns_notifier = event_notifier is None
        self._committed_event_runs = set()
        self._event_batcher = None
        self._lock = threading.RLock()
        self._closed = False
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.path,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            def initialize_once() -> None:
                self._conn.execute("PRAGMA busy_timeout = 30000")
                if self.path != ":memory:" and not self.path.startswith("file:"):
                    self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.executescript(_TABLES_SCHEMA)
                columns = {
                    row["name"]
                    for row in self._conn.execute("PRAGMA table_info(runs)").fetchall()
                }
                for column in (
                        "owner",
                        "instance_id",
                        "heartbeat_at",
                        "cancel_requested_at",
                        "cancel_reason",
                ):
                    if column not in columns:
                        self._conn.execute(
                            f"ALTER TABLE runs ADD COLUMN {column} TEXT"
                        )
                self._migrate_legacy_idempotency_unique()
                self._conn.executescript(_INDEX_SCHEMA)

            retry_sqlite_init(initialize_once)

    def _migrate_legacy_idempotency_unique(self) -> None:
        """Replace the legacy global unique key with an owner-scoped index.

        Older databases declared ``idempotency_key TEXT UNIQUE`` (a single
        column autoindex).  SQLite cannot drop that constraint in place, so the
        table is rebuilt with the same data and without the old constraint;
        ``_INDEX_SCHEMA`` then creates the owner-scoped unique index.
        """

        legacy = False
        for index_row in self._conn.execute("PRAGMA index_list(runs)").fetchall():
            if not int(index_row["unique"]):
                continue
            columns = [
                info["name"]
                for info in self._conn.execute(
                    f'PRAGMA index_info("{index_row["name"]}")'
                ).fetchall()
            ]
            if columns == ["idempotency_key"]:
                legacy = True
                break
        if not legacy:
            return
        with self._transaction() as conn:
            conn.execute("DROP TABLE IF EXISTS runs_migrated")
            conn.execute(_RUNS_MIGRATED_TABLE)
            conn.execute(
                f"""
                INSERT INTO runs_migrated ({_RUNS_MIGRATED_COLUMNS})
                SELECT {_RUNS_MIGRATED_COLUMNS} FROM runs
                """
            )
            conn.execute("DROP TABLE runs")
            conn.execute("ALTER TABLE runs_migrated RENAME TO runs")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock, (self.storage_quota.admission() if self.storage_quota else nullcontext()):
            if self._closed:
                raise RuntimeError("run store is closed")
            self._conn.execute("BEGIN IMMEDIATE")
            self._committed_event_runs = set()
            try:
                yield self._conn
                if self.storage_quota:
                    self.storage_quota.check(self._conn, self.path)
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
                if self._committed_event_runs:
                    self.event_notifier.publish(self._committed_event_runs)

    def event_ticket(self, run_id):
        return self.event_notifier.ticket(run_id)

    async def wait_for_events(self, run_id, ticket, *, timeout=1.0):
        return await self.event_notifier.wait(run_id, ticket, timeout)

    def _row_to_record(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            idempotency_key=row["idempotency_key"],
            status=RunStatus(row["status"]),
            input=json_loads(row["input"]),
            result=json_loads(row["result"]),
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            owner=row["owner"],
            instance_id=row["instance_id"],
            heartbeat_at=row["heartbeat_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> RunEvent:
        return RunEvent(
            run_id=row["run_id"],
            seq=int(row["seq"]),
            type=row["type"],
            created_at=row["created_at"],
            payload=json_loads(row["payload"]),
            schema_version=int(row["schema_version"]),
        )

    def _row_to_approval(self, row: sqlite3.Row) -> ApprovalRecord:
        request_value = json_loads(row["request"])
        result_value = json_loads(row["result"])
        return ApprovalRecord(
            run_id=row["run_id"],
            approval_id=row["approval_id"],
            status=row["status"],
            request=request_value if isinstance(request_value, dict) else {},
            decision=row["decision"],
            result=result_value if isinstance(result_value, dict) else result_value,
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )

    def _append_event(
            self,
            conn: sqlite3.Connection,
            run_id: str,
            event_type: str,
            payload: Any,
            *,
            created_at: str | None = None,
            schema_version: int = EVENT_SCHEMA_VERSION,
    ) -> RunEvent:
        """Insert the next sequence event inside an open write transaction.

        ``BEGIN IMMEDIATE`` serializes writers so ``MAX(seq)+1`` is computed and
        inserted atomically; the (run_id, seq) primary key is a second guard.
        """

        if self._event_batcher is not None:
            from .event_batcher import LOW_PRIORITY
            if event_type not in LOW_PRIORITY:
                self._event_batcher.flush(run_id, conn=conn)
            if event_type in {'run.succeeded', 'run.failed', 'run.cancelled', 'run.unknown'}:
                self._event_batcher.finish_run(run_id)
        now = created_at or utc_now()
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        seq = int(row["next_seq"])
        self._committed_event_runs.add(run_id)
        conn.execute(
            """
            INSERT INTO events (run_id, seq, type, created_at, payload, schema_version)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                seq,
                event_type,
                now,
                json_dumps(payload),
                int(schema_version),
            ),
        )
        cutoff = seq - self.event_buffer_size
        if cutoff > 0:
            # Keep a bounded per-run window: retain the newest
            # ``event_buffer_size`` events and drop older ones.
            conn.execute(
                "DELETE FROM events WHERE run_id = ? AND seq <= ?",
                (run_id, cutoff),
            )
        return RunEvent(
            run_id=run_id,
            seq=seq,
            type=event_type,
            created_at=now,
            payload=payload,
            schema_version=int(schema_version),
        )

    def _resolve_existing_run_for_key(
            self,
            row: sqlite3.Row,
            input_value: Any,
            key: str,
    ) -> tuple[RunRecord, bool]:
        record = self._row_to_record(row)
        if not _inputs_equal(record.input, input_value):
            raise IdempotencyConflictError(
                f"idempotency key {key!r} was already used with a different input",
                existing_run_id=record.id,
                idempotency_key=key,
            )
        return record, False

    def create_run(
            self,
            input_value: Any,
            idempotency_key: str | None = None,
            owner: str | None = None,
            *,
            max_active_runs: int | None = None,
            max_queued_runs: int | None = None,
    ) -> tuple[RunRecord, bool]:
        """Create a queued run, or return the existing run for a duplicate key.

        Returns ``(record, created)``.  ``created`` is ``False`` when an
        existing run in the same owner namespace matches both the idempotency
        key and the input; the same run is returned and no new execution is
        enqueued.  Reusing the same owner/key with a different input raises
        :class:`IdempotencyConflictError`.

        When ``max_active_runs``/``max_queued_runs`` are supplied, the limit
        check and the insert happen inside the same write transaction, so
        concurrent submitters cannot both slip past a full limit.
        """

        _validate_limit("max_active_runs", max_active_runs)
        _validate_limit("max_queued_runs", max_queued_runs)
        key = _normalize_key(idempotency_key)
        input_text = json_dumps(input_value)
        run_id = f"run_{uuid4().hex}"
        now = utc_now()
        with self._transaction() as conn:
            if key is not None:
                row = conn.execute(
                    "SELECT * FROM runs WHERE idempotency_key = ? AND owner IS ?",
                    (key, owner),
                ).fetchone()
                if row is not None:
                    return self._resolve_existing_run_for_key(
                        row, input_value, key
                    )
            if max_active_runs is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM runs WHERE status IN (?, ?)",
                    (
                        RunStatus.RUNNING.value,
                        RunStatus.WAITING_APPROVAL.value,
                    ),
                ).fetchone()
                active = int(row["count"])
                if active >= max_active_runs:
                    raise RunLimitExceededError(
                        "active run limit exceeded: "
                        f"running={active}, limit={max_active_runs} "
                        "(AEGIS_MAX_ACTIVE_RUNS)",
                        kind="active",
                        current=active,
                        limit=max_active_runs,
                    )
            if max_queued_runs is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM runs WHERE status = ?",
                    (RunStatus.QUEUED.value,),
                ).fetchone()
                queued = int(row["count"])
                if queued >= max_queued_runs:
                    raise RunLimitExceededError(
                        "queued run limit exceeded: "
                        f"queued={queued}, limit={max_queued_runs} "
                        "(AEGIS_MAX_QUEUED_RUNS)",
                        kind="queued",
                        current=queued,
                        limit=max_queued_runs,
                    )
            try:
                conn.execute(
                    """
                    INSERT INTO runs
                        (id, idempotency_key, status, input, created_at, updated_at, owner)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        key,
                        RunStatus.QUEUED.value,
                        input_text,
                        now,
                        now,
                        owner,
                    ),
                )
            except sqlite3.IntegrityError:
                # Another connection won the unique-key race; reuse its row.
                if key is None:
                    raise
                row = conn.execute(
                    "SELECT * FROM runs WHERE idempotency_key = ? AND owner IS ?",
                    (key, owner),
                ).fetchone()
                if row is None:
                    raise
                return self._resolve_existing_run_for_key(
                    row, input_value, key
                )
            self._append_event(
                conn,
                run_id,
                "run.queued",
                {"status": RunStatus.QUEUED.value, "idempotency_key": key},
                created_at=now,
            )
        record = self.get_run(run_id)
        assert record is not None
        return record, True

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            row = self._conn.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_idempotency_key(
            self,
            idempotency_key: str,
            owner: str | None = None,
    ) -> RunRecord | None:
        key = _normalize_key(idempotency_key)
        if key is None:
            return None
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            row = self._conn.execute(
                "SELECT * FROM runs WHERE idempotency_key = ? AND owner IS ?",
                (key, owner),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_runs(self, status: RunStatus | str | None = None) -> list[RunRecord]:
        query = "SELECT * FROM runs"
        params: tuple[Any, ...] = ()
        if status is not None:
            value = status.value if isinstance(status, RunStatus) else str(status)
            query += " WHERE status = ?"
            params = (value,)
        query += " ORDER BY created_at ASC, rowid ASC"
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_recent_runs(self, *, owner: str | None = None, limit: int = 100,
                         offset: int = 0) -> list[RunRecord]:
        """Bounded newest-first console history, filtered before pagination."""
        query = "SELECT * FROM runs"
        params: list[Any] = []
        if owner is not None:
            query += " WHERE owner = ?"
            params.append(owner)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_queued_ids(self) -> list[str]:
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE status = ? ORDER BY created_at ASC, rowid ASC",
                (RunStatus.QUEUED.value,),
            ).fetchall()
        return [row["id"] for row in rows]

    def claim_run(
            self,
            run_id: str,
            instance_id: str | None = None,
            max_active_runs: int | None = None,
    ) -> bool:
        """Atomically move a queued run to running within the active limit.

        Records the claiming ``instance_id`` (when supplied) and the initial
        ``heartbeat_at``; the heartbeat identifies which live service instance
        owns the running row for reconciliation.  When ``max_active_runs`` is
        supplied the active count is checked in the same write transaction as
        the claim, so concurrent claims cannot exceed the limit; a refused run
        stays ``queued`` for a later claim attempt.

        Returns ``True`` only when this call moved the run to ``running``.
        """

        _validate_limit("max_active_runs", max_active_runs)
        now = utc_now()
        with self._transaction() as conn:
            if max_active_runs is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM runs WHERE status IN (?, ?)",
                    (
                        RunStatus.RUNNING.value,
                        RunStatus.WAITING_APPROVAL.value,
                    ),
                ).fetchone()
                active = int(row["count"])
                if active >= max_active_runs:
                    return False
            cursor = conn.execute(
                """
                UPDATE runs
                SET status = ?, started_at = ?, updated_at = ?,
                    instance_id = ?, heartbeat_at = ?
                WHERE id = ? AND status = ?
                """,
                (
                    RunStatus.RUNNING.value,
                    now,
                    now,
                    instance_id,
                    now,
                    run_id,
                    RunStatus.QUEUED.value,
                ),
            )
            if cursor.rowcount != 1:
                return False
            self._append_event(
                conn,
                run_id,
                "run.running",
                {"status": RunStatus.RUNNING.value, "started_at": now},
                created_at=now,
            )
            return True

    def mark_waiting_approval(
            self,
            run_id: str,
            approval_id: str,
            tool_name: str | None = None,
    ) -> RunRecord | None:
        """Move a running run to ``waiting_approval`` and append its event.

        The event payload carries the ``approval_id`` and ``tool_name`` so SSE
        clients can surface the pending approval and decide it over HTTP.
        """

        now = utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET status = ?, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (
                    RunStatus.WAITING_APPROVAL.value,
                    now,
                    run_id,
                    RunStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                return None
            self._append_event(
                conn,
                run_id,
                "run.waiting_approval",
                {
                    "status": RunStatus.WAITING_APPROVAL.value,
                    "approval_id": approval_id,
                    "tool_name": tool_name,
                    "updated_at": now,
                },
                created_at=now,
            )
        return self.get_run(run_id)

    def resume_running(
            self,
            run_id: str,
            approval_id: str | None = None,
            decision: str | None = None,
    ) -> RunRecord | None:
        """Move an approved ``waiting_approval`` run back to ``running``."""

        now = utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET status = ?, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (
                    RunStatus.RUNNING.value,
                    now,
                    run_id,
                    RunStatus.WAITING_APPROVAL.value,
                ),
            )
            if cursor.rowcount != 1:
                return None
            payload: dict[str, Any] = {
                "status": RunStatus.RUNNING.value,
                "resumed": True,
                "updated_at": now,
            }
            if approval_id is not None:
                payload["approval_id"] = approval_id
            if decision is not None:
                payload["decision"] = decision
            self._append_event(
                conn,
                run_id,
                "run.running",
                payload,
                created_at=now,
            )
        return self.get_run(run_id)

    def touch_heartbeat(
            self,
            run_id: str,
            instance_id: str | None = None,
    ) -> bool:
        """Refresh ``heartbeat_at`` for an active run owned by this instance."""

        now = utc_now()
        active_statuses = (
            RunStatus.RUNNING.value,
            RunStatus.WAITING_APPROVAL.value,
        )
        with self._transaction() as conn:
            if instance_id is None:
                cursor = conn.execute(
                    """
                    UPDATE runs SET heartbeat_at = ?
                    WHERE id = ? AND status IN (?, ?)
                    """,
                    (now, run_id, *active_statuses),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE runs SET heartbeat_at = ?
                    WHERE id = ? AND status IN (?, ?) AND instance_id IS ?
                    """,
                    (now, run_id, *active_statuses, instance_id),
                )
            return cursor.rowcount == 1

    def touch_instance_heartbeats(self, instance_id: str) -> int:
        """Refresh heartbeats for all active rows owned by ``instance_id``."""

        if not instance_id:
            return 0
        now = utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs SET heartbeat_at = ?
                WHERE status IN (?, ?) AND instance_id = ?
                """,
                (
                    now,
                    RunStatus.RUNNING.value,
                    RunStatus.WAITING_APPROVAL.value,
                    instance_id,
                ),
            )
            return int(cursor.rowcount)

    def mark_succeeded(self, run_id: str, result: Any) -> RunRecord | None:
        """Finish a running run as succeeded unless a cancel persisted first.

        A persisted cancel request wins over success: reading the run row
        inside the same write transaction, an active run with
        ``cancel_requested_at`` transitions to ``cancelled`` (result NULL,
        error = cancel reason, one terminal ``run.cancelled`` event) instead
        of ``run.succeeded``.  The conditional status predicate is preserved.
        """

        now = utc_now()
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT status, cancel_requested_at, cancel_reason
                FROM runs WHERE id = ?
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            if (
                    row["status"] == RunStatus.RUNNING.value
                    and row["cancel_requested_at"] is not None
            ):
                reason = row["cancel_reason"] or _DEFAULT_CANCEL_ERROR
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, result = NULL, error = ?,
                        finished_at = ?, updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        RunStatus.CANCELLED.value,
                        reason,
                        now,
                        now,
                        run_id,
                        RunStatus.RUNNING.value,
                    ),
                )
                if cursor.rowcount != 1:
                    return None
                self._append_event(
                    conn,
                    run_id,
                    "run.cancelled",
                    {
                        "status": RunStatus.CANCELLED.value,
                        "error": reason,
                        "finished_at": now,
                    },
                    created_at=now,
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, result = ?, error = NULL, finished_at = ?, updated_at = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        RunStatus.SUCCEEDED.value,
                        json_dumps(result),
                        now,
                        now,
                        run_id,
                        RunStatus.RUNNING.value,
                    ),
                )
                if cursor.rowcount != 1:
                    return None
                self._append_event(
                    conn,
                    run_id,
                    "run.succeeded",
                    {
                        "status": RunStatus.SUCCEEDED.value,
                        "result": result,
                        "finished_at": now,
                    },
                    created_at=now,
                )
        return self.get_run(run_id)

    def mark_failed(self, run_id: str, error: str) -> RunRecord | None:
        """Finish an active run as failed unless a cancel persisted first.

        A persisted cancel request wins over failure: reading the run row
        inside the same write transaction, an active run with
        ``cancel_requested_at`` transitions to ``cancelled`` (result NULL,
        error = cancel reason, one terminal ``run.cancelled`` event) instead
        of ``run.failed``.  The conditional status predicate is preserved.
        """

        now = utc_now()
        active_statuses = (
            RunStatus.RUNNING.value,
            RunStatus.WAITING_APPROVAL.value,
        )
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT status, cancel_requested_at, cancel_reason
                FROM runs WHERE id = ?
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            if (
                    row["status"] in active_statuses
                    and row["cancel_requested_at"] is not None
            ):
                reason = row["cancel_reason"] or _DEFAULT_CANCEL_ERROR
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, result = NULL, error = ?,
                        finished_at = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?)
                    """,
                    (
                        RunStatus.CANCELLED.value,
                        reason,
                        now,
                        now,
                        run_id,
                        *active_statuses,
                    ),
                )
                if cursor.rowcount != 1:
                    return None
                self._append_event(
                    conn,
                    run_id,
                    "run.cancelled",
                    {
                        "status": RunStatus.CANCELLED.value,
                        "error": reason,
                        "finished_at": now,
                    },
                    created_at=now,
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, result = NULL, error = ?, finished_at = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?)
                    """,
                    (
                        RunStatus.FAILED.value,
                        error,
                        now,
                        now,
                        run_id,
                        *active_statuses,
                    ),
                )
                if cursor.rowcount != 1:
                    return None
                self._append_event(
                    conn,
                    run_id,
                    "run.failed",
                    {
                        "status": RunStatus.FAILED.value,
                        "error": error,
                        "finished_at": now,
                    },
                    created_at=now,
                )
        return self.get_run(run_id)

    def cancel_queued(self, run_id: str, reason: str) -> RunRecord | None:
        """Cancel a run that has not started yet."""

        now = utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET status = ?, error = ?, finished_at = ?, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (
                    RunStatus.CANCELLED.value,
                    reason,
                    now,
                    now,
                    run_id,
                    RunStatus.QUEUED.value,
                ),
            )
            if cursor.rowcount != 1:
                return None
            self._append_event(
                conn,
                run_id,
                "run.cancelled",
                {
                    "status": RunStatus.CANCELLED.value,
                    "error": reason,
                    "finished_at": now,
                },
                created_at=now,
            )
        return self.get_run(run_id)

    def request_cancel(self, run_id: str, reason: str) -> RunRecord | None:
        """Persist a cooperative cancellation request for an active run.

        Atomically records ``cancel_requested_at``/``cancel_reason`` and appends
        one non-terminal ``run.cancel_requested`` event.  Repeating the request
        for an active run is idempotent: the original reason/timestamp and
        single event are kept.  Returns ``None`` when the run is missing or is
        not ``running``/``waiting_approval`` (terminal or queued).
        """

        now = utc_now()
        active_statuses = (
            RunStatus.RUNNING.value,
            RunStatus.WAITING_APPROVAL.value,
        )
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET cancel_requested_at = ?, cancel_reason = ?
                WHERE id = ? AND status IN (?, ?)
                    AND cancel_requested_at IS NULL
                """,
                (now, reason, run_id, *active_statuses),
            )
            row = conn.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            if cursor.rowcount == 1:
                self._append_event(
                    conn,
                    run_id,
                    "run.cancel_requested",
                    {"status": row["status"], "reason": reason},
                    created_at=now,
                )
                return self._row_to_record(row)
            if (
                    row["cancel_requested_at"] is not None
                    and row["status"] in active_statuses
            ):
                # Already requested for an active run: keep the first
                # reason/timestamp and do not append a duplicate event.
                return self._row_to_record(row)
            return None

    def get_cancel_requests(self, run_ids: Iterable[str]) -> dict[str, str]:
        """Return pending cancel reasons for active runs among ``run_ids``."""

        ids = list(run_ids)
        if not ids:
            return {}
        placeholders = ", ".join("?" for _ in ids)
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(
                f"""
                SELECT id, cancel_reason FROM runs
                WHERE id IN ({placeholders})
                    AND cancel_requested_at IS NOT NULL
                    AND status IN (?, ?)
                """,
                (
                    *ids,
                    RunStatus.RUNNING.value,
                    RunStatus.WAITING_APPROVAL.value,
                ),
            ).fetchall()
        return {row["id"]: row["cancel_reason"] for row in rows}

    def mark_cancelled(self, run_id: str, reason: str) -> RunRecord | None:
        """Finish a running run as cancelled after cooperative cancellation."""

        now = utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET status = ?, result = NULL, error = ?, finished_at = ?, updated_at = ?
                WHERE id = ? AND status IN (?, ?)
                """,
                (
                    RunStatus.CANCELLED.value,
                    reason,
                    now,
                    now,
                    run_id,
                    RunStatus.RUNNING.value,
                    RunStatus.WAITING_APPROVAL.value,
                ),
            )
            if cursor.rowcount != 1:
                return None
            self._append_event(
                conn,
                run_id,
                "run.cancelled",
                {
                    "status": RunStatus.CANCELLED.value,
                    "error": reason,
                    "finished_at": now,
                },
                created_at=now,
            )
        return self.get_run(run_id)

    def reconcile_on_startup(
            self,
            instance_id: str | None = None,
            heartbeat_ttl: float | None = None,
            now: datetime | None = None,
    ) -> list[RunRecord]:
        """Recover only stale ``running`` rows on service startup.

        Running work left by the *same* instance identity or whose heartbeat is
        missing/older than ``heartbeat_ttl`` is ambiguous: it may have produced
        side effects before crashing.  Such rows are marked ``unknown`` and
        never replayed automatically.  Running rows owned by another instance
        whose heartbeat is still fresh are left untouched.

        ``heartbeat_ttl`` defaults to :data:`DEFAULT_HEARTBEAT_TTL_SECONDS`
        (60 seconds) and is configured via ``AEGIS_RUN_HEARTBEAT_TTL``.
        """

        ttl = _normalize_heartbeat_ttl(heartbeat_ttl)
        now_dt = _normalize_utc_now(now)

        now_text = utc_now()
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT id, instance_id, heartbeat_at FROM runs WHERE status IN (?, ?)",
                (RunStatus.RUNNING.value, RunStatus.WAITING_APPROVAL.value),
            ).fetchall()
            ids: list[str] = []
            for row in rows:
                row_instance = row["instance_id"]
                if row_instance is None:
                    stale = True  # legacy/unowned running row
                elif instance_id is not None and row_instance == instance_id:
                    stale = True  # leftover from this same instance identity
                else:
                    heartbeat = _parse_utc_timestamp(row["heartbeat_at"])
                    if heartbeat is None:
                        stale = True
                    else:
                        age = (now_dt - heartbeat).total_seconds()
                        stale = age >= ttl
                if not stale:
                    continue
                run_id = row["id"]
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, error = ?, finished_at = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?)
                    """,
                    (
                        RunStatus.UNKNOWN.value,
                        RESTART_UNKNOWN_ERROR,
                        now_text,
                        now_text,
                        run_id,
                        RunStatus.RUNNING.value,
                        RunStatus.WAITING_APPROVAL.value,
                    ),
                )
                if cursor.rowcount == 1:
                    ids.append(run_id)
                    self._append_event(
                        conn,
                        run_id,
                        "run.unknown",
                        {
                            "status": RunStatus.UNKNOWN.value,
                            "error": RESTART_UNKNOWN_ERROR,
                            "finished_at": now_text,
                        },
                        created_at=now_text,
                    )
        return [
            record
            for record in (self.get_run(run_id) for run_id in ids)
            if record is not None
        ]

    def reconcile_stale_heartbeats(
            self,
            heartbeat_ttl: float | None = None,
            now: datetime | None = None,
    ) -> list[RunRecord]:
        """Recover active runs whose heartbeat is missing or expired.

        Unlike :meth:`reconcile_on_startup`, this runtime scan only checks
        ``heartbeat_at`` (never the owning instance id): fresh heartbeats from
        this or another live instance are left untouched, while active rows
        whose heartbeat is missing/unparseable or at least ``heartbeat_ttl``
        seconds old are marked ``unknown`` (never replayed) with a
        ``run.unknown`` event.
        """

        ttl = _normalize_heartbeat_ttl(heartbeat_ttl)
        now_dt = _normalize_utc_now(now)
        now_text = utc_now()
        ids: list[str] = []
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT id, heartbeat_at FROM runs WHERE status IN (?, ?)",
                (
                    RunStatus.RUNNING.value,
                    RunStatus.WAITING_APPROVAL.value,
                ),
            ).fetchall()
            for row in rows:
                heartbeat = _parse_utc_timestamp(row["heartbeat_at"])
                if heartbeat is None:
                    stale = True
                else:
                    stale = (now_dt - heartbeat).total_seconds() >= ttl
                if not stale:
                    continue
                run_id = row["id"]
                cursor = conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, error = ?, finished_at = ?, updated_at = ?
                    WHERE id = ? AND status IN (?, ?)
                    """,
                    (
                        RunStatus.UNKNOWN.value,
                        STALE_HEARTBEAT_ERROR,
                        now_text,
                        now_text,
                        run_id,
                        RunStatus.RUNNING.value,
                        RunStatus.WAITING_APPROVAL.value,
                    ),
                )
                if cursor.rowcount == 1:
                    ids.append(run_id)
                    self._append_event(
                        conn,
                        run_id,
                        "run.unknown",
                        {
                            "status": RunStatus.UNKNOWN.value,
                            "error": STALE_HEARTBEAT_ERROR,
                            "finished_at": now_text,
                        },
                        created_at=now_text,
                    )
        return [
            record
            for record in (self.get_run(run_id) for run_id in ids)
            if record is not None
        ]

    def delete_run(self, run_id: str) -> bool:
        """Delete a still-queued run row together with its events/approvals.

        Used to roll back a submission that could not be handed to the
        in-memory queue (HTTP 429): no record remains to shadow the
        idempotency key, so a retry with the same key can create a new run.
        """

        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM runs WHERE id = ? AND status = ?",
                (run_id, RunStatus.QUEUED.value),
            )
            if cursor.rowcount != 1:
                return False
            conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM approvals WHERE run_id = ?", (run_id,))
            return True

    # -- events -------------------------------------------------------------

    def append_event(
            self,
            run_id: str,
            event_type: str,
            payload: Any = None,
            *,
            schema_version: int = EVENT_SCHEMA_VERSION,
    ) -> RunEvent | None:
        """Append a custom event to a run log; returns None for unknown runs."""

        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")
        if (
                isinstance(schema_version, bool)
                or not isinstance(schema_version, int)
                or schema_version < 1
        ):
            raise ValueError("schema_version must be a positive integer")
        with self._transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM runs WHERE id = ?", (run_id,)
            ).fetchone() is None:
                return None
            return self._append_event(
                conn,
                run_id,
                event_type,
                {} if payload is None else payload,
                schema_version=schema_version,
            )

    def list_events(
            self,
            run_id: str,
            after: int = 0,
            limit: int = 100,
    ) -> list[RunEvent]:
        """Return retained events with ``seq > after`` in ascending order."""

        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise EventCursorError("event cursor is invalid or unavailable")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(
                """
                SELECT * FROM events
                WHERE run_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (run_id, after, limit),
            ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def latest_event_seq(self, run_id: str) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row["max_seq"])

    def validate_event_cursor(self, run_id: str, cursor: int) -> None:
        """Raise :class:`EventCursorError` unless ``cursor`` can resume cleanly.

        A cursor is accepted only when it is non-negative, does not point into
        the future, and every event after it is still in the retained window.
        """

        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            raise EventCursorError("event cursor is invalid or unavailable")
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            row = self._conn.execute(
                """
                SELECT MIN(seq) AS min_seq, MAX(seq) AS max_seq
                FROM events WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        if row["max_seq"] is None:
            if cursor == 0:
                return
            raise EventCursorError("event cursor is unavailable for this run")
        min_seq = int(row["min_seq"])
        max_seq = int(row["max_seq"])
        if cursor > max_seq or cursor < min_seq - 1:
            raise EventCursorError("event cursor is expired or unavailable")

    # -- approvals ----------------------------------------------------------

    def create_approval(
            self,
            run_id: str,
            approval_id: str | None = None,
            *,
            request: Mapping[str, Any] | None = None,
    ) -> ApprovalRecord | None:
        """Register a pending approval for a run; None if the run is unknown."""

        if approval_id is None:
            approval_id = f"apr_{uuid4().hex}"
        if not isinstance(approval_id, str) or not approval_id.strip():
            raise ValueError("approval_id must be a non-empty string")
        approval_id = approval_id.strip()
        request_dict = dict(request or {})
        now = utc_now()
        with self._transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM runs WHERE id = ?", (run_id,)
            ).fetchone() is None:
                return None
            row = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                (run_id, approval_id),
            ).fetchone()
            if row is not None:
                return self._row_to_approval(row)
            conn.execute(
                """
                INSERT INTO approvals
                    (run_id, approval_id, status, request, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    approval_id,
                    APPROVAL_STATUS_PENDING,
                    json_dumps(request_dict),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                (run_id, approval_id),
            ).fetchone()
            assert row is not None
            return self._row_to_approval(row)

    def get_approval(self, run_id: str, approval_id: str) -> ApprovalRecord | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                (run_id, approval_id),
            ).fetchone()
        return self._row_to_approval(row) if row is not None else None

    def expire_approval(
            self,
            run_id: str,
            approval_id: str,
            reason: str | None = None,
    ) -> ApprovalRecord | None:
        """Expire a pending approval; already decided approvals are unchanged.

        Returns ``None`` when the approval is unknown.  The transition is a
        conditional ``pending -> expired`` update committed atomically with
        its result payload; expiry never issues a token.
        """

        now = utc_now()
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                (run_id, approval_id),
            ).fetchone()
            if row is None:
                return None
            record = self._row_to_approval(row)
            if record.status != APPROVAL_STATUS_PENDING:
                return record
            return self._expire_approval_in_txn(
                conn, run_id, approval_id, reason, now
            )

    def _expire_approval_in_txn(
            self,
            conn: sqlite3.Connection,
            run_id: str,
            approval_id: str,
            reason: str | None,
            now: str,
    ) -> ApprovalRecord:
        result = {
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
        }
        cursor = conn.execute(
            """
            UPDATE approvals
            SET status = ?, decision = 'expire', result = ?, decided_at = ?
            WHERE run_id = ? AND approval_id = ? AND status = ?
            """,
            (
                APPROVAL_STATUS_EXPIRED,
                json_dumps(result),
                now,
                run_id,
                approval_id,
                APPROVAL_STATUS_PENDING,
            ),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("approval state changed concurrently")
        row = conn.execute(
            "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
            (run_id, approval_id),
        ).fetchone()
        assert row is not None
        return self._row_to_approval(row)

    def _pending_approval_expiry_reason(
            self,
            conn: sqlite3.Connection,
            run_id: str,
            record: ApprovalRecord,
            now: str,
    ) -> str | None:
        run_row = conn.execute(
            "SELECT status FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if (
                run_row is not None
                and run_row["status"] in _TERMINAL_RUN_STATUS_VALUES
        ):
            return "terminal"
        request = record.request if isinstance(record.request, Mapping) else {}
        expires_at = request.get("expires_at")
        if expires_at is not None:
            parsed_expires = _parse_iso_utc(expires_at)
            parsed_now = _parse_iso_utc(now)
            if (
                    parsed_expires is not None
                    and parsed_now is not None
                    and parsed_expires <= parsed_now
            ):
                return "expired"
        return None

    def list_approvals(self, run_id: str) -> list[ApprovalRecord]:
        with self._lock:
            if self._closed:
                raise RuntimeError("run store is closed")
            rows = self._conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? ORDER BY created_at ASC, rowid ASC",
                (run_id,),
            ).fetchall()
        return [self._row_to_approval(row) for row in rows]

    def decide_approval(
            self,
            run_id: str,
            approval_id: str,
            decision: str,
            *,
            result_builder: Callable[[ApprovalRecord, str, str], Mapping[str, Any]] | None = None,
    ) -> tuple[ApprovalRecord, bool]:
        """Decide an approval exactly once.

        Returns ``(record, created)`` where ``created`` is False for an
        idempotent repeat of the same decision (returning the stored original
        result).  A conflicting decision raises :class:`ApprovalConflictError`;
        an unknown approval raises :class:`ApprovalNotFoundError`.  The
        result builder runs inside the write transaction so a decision and its
        result (e.g. an H3 approval token) are committed atomically once.

        A pending approval on a terminal run, or whose request ``expires_at``
        has passed, is transitioned to ``expired`` instead of being decided
        (no token is issued).  That expiry is committed before
        :class:`ApprovalConflictError` is raised because raising inside the
        transaction would roll it back.
        """

        normalized = normalize_approval_decision(decision)
        expired_record: ApprovalRecord | None = None
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                (run_id, approval_id),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(
                    f"approval {approval_id!r} not found for run {run_id!r}"
                )
            record = self._row_to_approval(row)
            if record.status != APPROVAL_STATUS_PENDING:
                # Idempotent repeats of an already-decided approval stay
                # unchanged even when the run later becomes terminal.
                if record.decision == normalized:
                    return record, False
                raise ApprovalConflictError(record)
            now = utc_now()
            expiry_reason = self._pending_approval_expiry_reason(
                conn, run_id, record, now
            )
            if expiry_reason is not None:
                expired_record = self._expire_approval_in_txn(
                    conn, run_id, approval_id, expiry_reason, now
                )
            else:
                status = (
                    APPROVAL_STATUS_APPROVED
                    if normalized == "approve"
                    else APPROVAL_STATUS_REJECTED
                )
                if result_builder is not None:
                    built = result_builder(record, normalized, now)
                    result = dict(built) if isinstance(built, Mapping) else {"value": built}
                else:
                    result = {
                        "run_id": run_id,
                        "approval_id": approval_id,
                        "status": status,
                        "decision": normalized,
                        "decided_at": now,
                    }
                cursor = conn.execute(
                    """
                    UPDATE approvals
                    SET status = ?, decision = ?, result = ?, decided_at = ?
                    WHERE run_id = ? AND approval_id = ? AND status = ?
                    """,
                    (
                        status,
                        normalized,
                        json_dumps(result),
                        now,
                        run_id,
                        approval_id,
                        APPROVAL_STATUS_PENDING,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("approval state changed concurrently")
                row = conn.execute(
                    "SELECT * FROM approvals WHERE run_id = ? AND approval_id = ?",
                    (run_id, approval_id),
                ).fetchone()
                assert row is not None
                return self._row_to_approval(row), True
        if expired_record is None:
            raise RuntimeError("approval decision did not complete")
        raise ApprovalConflictError(expired_record)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._event_batcher is not None:
                self._event_batcher.close()
            self._closed = True
            self._conn.close()
            if self._owns_notifier:
                self.event_notifier.release()

    def __enter__(self) -> "SQLiteRunStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "DEFAULT_HEARTBEAT_TTL_SECONDS",
    "RESTART_UNKNOWN_ERROR",
    "STALE_HEARTBEAT_ERROR",
    "SQLiteRunStore",
]
