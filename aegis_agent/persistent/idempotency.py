"""Durable H2 idempotency storage backed by the transactional ControlStore.

The tool dispatcher builds one idempotency key per ``(version, session, tool,
canonical params)`` invocation and hands it to an :class:`IdempotencyStore`.
This module persists those keyed executions in ``persistent.ControlStore`` so
that duplicate deliveries are answered with the first terminal result even
after a process restart or from another store instance.

No schema migration is required: records use the existing ``records`` table
under :data:`IDEMPOTENCY_RECORD_KIND`. Key identity and conflict checks mirror
``submit_job``: the record id is
``canonical_digest({"agent": scope, "key": key})`` and reusing a key with a
different optional fingerprint raises :class:`StateConflict`, just like reusing
a Job idempotency key with different parameters.

Concurrency and failure semantics:
- ``get_or_reserve`` atomically either claims a pending reservation for this
  store instance (``owner=True``) or waits until the owner commits a terminal
  state. SQLite ``BEGIN IMMEDIATE`` transactions serialize claims across store
  instances and processes; waiters poll the database.
- ``complete`` and ``fail`` persist the terminal result/error. Cached errors are
  stored as ``{type, message}`` and rebuilt for later callers; custom exception
  classes that cannot be rebuilt become :class:`IdempotentOperationError`.
- ``mark_unknown`` persists an ``unknown`` state when an execution timed out,
  crashed, or otherwise has an undetermined outcome. Later ``get_or_reserve``
  calls return ``owner=False, unknown=True`` with an
  :class:`IdempotencyUnknownError` instead of re-executing the operation. Stale
  pending reservations left by a crashed process can also be marked unknown.
- ``reconcile`` is the host/programmatic reconciliation entry point: it resolves
  an ``unknown`` key to ``completed`` (with a result) or ``failed`` (with an
  error). Only ``unknown`` records may be reconciled.
- ``release`` removes a pending reservation (for example when the owning
  execution was cancelled before reaching a terminal state) so a waiter or a
  new caller may execute. Terminal and unknown records are never removed.
- A pending reservation is not stolen automatically because the owner may still
  be running. Setting ``lease_seconds`` never transfers ownership when a lease
  expires: observing an expired pending reservation transitions it to
  ``unknown`` and raises :class:`IdempotencyUnknownError` without issuing a new
  execution right. The previous owner cannot commit a late terminal write
  (fenced with :class:`StateConflict`), and the key converges only through
  :meth:`reconcile`.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Dict, List, Optional

from ..idempotency import (
    IdempotencyOutcome,
    IdempotencyStore,
    IdempotencyUnknownError,
)
from ..security import canonical_digest
from .store import ControlStore, StateConflict, dumps, uid

IDEMPOTENCY_RECORD_KIND = "tool_idempotency"
DEFAULT_SCOPE = "tool"
_MAX_ERROR_MESSAGE = 65536
_MAX_UNKNOWN_REASON = 4096

# Only simple single-message builtins are rebuilt faithfully. Exception types
# outside this table are replayed as IdempotentOperationError with their type
# name preserved, so no arbitrary class is imported from stored data.
_BUILTIN_ERROR_TYPES = {
    cls.__name__: cls
    for cls in (
        Exception,
        ArithmeticError,
        AssertionError,
        AttributeError,
        EOFError,
        FileNotFoundError,
        IndexError,
        KeyError,
        LookupError,
        NotImplementedError,
        OSError,
        OverflowError,
        PermissionError,
        RuntimeError,
        TimeoutError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    )
}


class IdempotentOperationError(RuntimeError):
    """Terminal error replayed from durable storage.

    Used when the original exception class is not a simple builtin exception and
    therefore cannot be reconstructed safely from persisted data.
    """

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.error_message = message


def _error_payload(error: BaseException) -> Dict[str, str]:
    message = str(error)
    if len(message) > _MAX_ERROR_MESSAGE:
        message = message[:_MAX_ERROR_MESSAGE] + " [truncated]"
    return {"type": type(error).__name__, "message": message}


def _unknown_reason(reason: Optional[str]) -> str:
    if reason is None:
        return ""
    if not isinstance(reason, str):
        raise TypeError("reason must be a string or None")
    if len(reason) > _MAX_UNKNOWN_REASON:
        return reason[:_MAX_UNKNOWN_REASON] + " [truncated]"
    return reason


def _unknown_error(key: str, record: Dict[str, Any]) -> IdempotencyUnknownError:
    reason = record.get("unknown_reason")
    return IdempotencyUnknownError(key, reason if isinstance(reason, str) else "")


class ControlStoreIdempotencyStore(IdempotencyStore):
    """Durable :class:`IdempotencyStore` implementation on ``ControlStore``.

    Args:
        store: A :class:`ControlStore` instance. Records are kept in its
            existing ``records`` table, so no schema upgrade is needed.
        scope: Namespace mixed into the key identity, analogous to the owning
            agent in ``submit_job``. Two dispatchers that must not share cached
            results should use distinct scopes.
        poll_interval: Seconds between database polls while waiting for another
            owner's pending reservation to become terminal.
        lease_seconds: Optional expiry for pending reservations. ``None`` (the
            default) never expires a pending key. When set, observing an expired
            pending reservation marks it ``unknown`` and raises
            :class:`IdempotencyUnknownError` instead of transferring ownership
            to another executor; the key then converges through
            :meth:`reconcile`.
    """

    record_kind = IDEMPOTENCY_RECORD_KIND

    def __init__(
        self,
        store: ControlStore,
        *,
        scope: str = DEFAULT_SCOPE,
        poll_interval: float = 0.01,
        lease_seconds: Optional[float] = None,
    ) -> None:
        if not isinstance(scope, str) or not scope or len(scope.encode("utf-8")) > 256:
            raise ValueError("scope must be a non-empty string of at most 256 bytes")
        if (
            type(poll_interval) not in (int, float)
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise ValueError("poll_interval must be a positive finite number")
        if lease_seconds is not None and (
            type(lease_seconds) not in (int, float)
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("lease_seconds must be a positive finite number or None")
        self.store = store
        self.scope = scope
        self.poll_interval = float(poll_interval)
        self.lease_seconds = None if lease_seconds is None else float(lease_seconds)
        self._instance = uid()

    def _identity(self, key: str) -> str:
        if not isinstance(key, str) or not key:
            raise ValueError("idempotency key must be a non-empty string")
        # Same identity formula as submit_job: scope (agent) + idempotency key.
        return canonical_digest({"agent": self.scope, "key": key})

    def _new_record(
        self, identity: str, key: str, fingerprint: Optional[str], now: float
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "id": identity,
            "agent": self.scope,
            "key": key,
            "fingerprint": fingerprint,
            "status": "pending",
            "owner": self._instance,
            "created_at": now,
            "updated_at": now,
        }
        if self.lease_seconds is not None:
            record["expires_at"] = now + self.lease_seconds
        return record

    @staticmethod
    def _expired(record: Dict[str, Any], now: float) -> bool:
        expires_at = record.get("expires_at")
        return (
            isinstance(expires_at, (int, float))
            and not isinstance(expires_at, bool)
            and math.isfinite(expires_at)
            and now >= expires_at
        )

    @staticmethod
    def _lease_expired_reason(record: Dict[str, Any]) -> str:
        return (
            "pending reservation lease expired before a terminal outcome was "
            f"recorded (expires_at={record.get('expires_at')}); ownership was "
            "not transferred and the outcome is unknown pending reconciliation"
        )

    @staticmethod
    def _apply_unknown(record: Dict[str, Any], reason: str, now: float) -> None:
        """Mutate *record* into the durable unknown state."""
        record["status"] = "unknown"
        record["unknown_reason"] = _unknown_reason(reason)
        record.pop("result", None)
        record.pop("error", None)
        record.pop("expires_at", None)
        record["updated_at"] = now

    @staticmethod
    def _error_from_record(record: Dict[str, Any]) -> BaseException:
        payload = record.get("error")
        if not isinstance(payload, dict):
            return IdempotentOperationError(
                "UnknownError", "cached idempotency failure has no error details"
            )
        error_type = payload.get("type")
        message = payload.get("message")
        if not isinstance(error_type, str) or not error_type:
            error_type = "Exception"
        if not isinstance(message, str):
            message = ""
        error_class = _BUILTIN_ERROR_TYPES.get(error_type)
        if error_class is not None:
            try:
                return error_class(message)
            except Exception:
                pass
        return IdempotentOperationError(error_type, message)

    async def get_or_reserve(
        self, key: str, *, fingerprint: Optional[str] = None
    ) -> IdempotencyOutcome:
        """Atomically claim *key* or return/wait for its terminal outcome.

        ``fingerprint`` is optional. When provided, reusing an existing key with
        a different fingerprint raises :class:`StateConflict`, mirroring
        ``submit_job``'s idempotency-key conflict check.
        """
        identity = self._identity(key)
        if fingerprint is not None and (
            not isinstance(fingerprint, str) or not fingerprint
        ):
            raise ValueError("fingerprint must be a non-empty string or None")
        while True:
            lease_expired_reason: Optional[str] = None
            with self.store.transaction() as db:
                record = self.store.get(self.record_kind, identity, db)
                now = time.time()
                if record is None:
                    self.store.put(
                        self.record_kind,
                        self._new_record(identity, key, fingerprint, now),
                        db,
                    )
                    return IdempotencyOutcome(owner=True)
                if record.get("key") != key:
                    raise StateConflict("idempotency key identity conflict")
                stored_fingerprint = record.get("fingerprint")
                if (
                    fingerprint is not None
                    and stored_fingerprint is not None
                    and stored_fingerprint != fingerprint
                ):
                    raise StateConflict("idempotency key reused with different parameters")
                status = record.get("status")
                if status == "completed":
                    return IdempotencyOutcome(owner=False, result=record.get("result"))
                if status == "failed":
                    return IdempotencyOutcome(
                        owner=False, error=self._error_from_record(record)
                    )
                if status == "unknown":
                    return IdempotencyOutcome(
                        owner=False,
                        error=_unknown_error(key, record),
                        unknown=True,
                    )
                if status != "pending":
                    raise StateConflict("unsupported idempotency record state")
                adopt_fingerprint = fingerprint is not None and stored_fingerprint is None
                if self.lease_seconds is not None and self._expired(record, now):
                    # The previous owner may still be running: never transfer
                    # ownership or issue a second execution right. Persist the
                    # outcome as unknown so only reconciliation can converge it.
                    if adopt_fingerprint:
                        record["fingerprint"] = fingerprint
                    lease_expired_reason = self._lease_expired_reason(record)
                    self._apply_unknown(record, lease_expired_reason, now)
                    lease_expired_reason = record["unknown_reason"]
                    self.store.put(self.record_kind, record, db)
                elif adopt_fingerprint:
                    record["fingerprint"] = fingerprint
                    record["updated_at"] = now
                    self.store.put(self.record_kind, record, db)
            if lease_expired_reason is not None:
                # Raise after the transaction commits so the unknown state is
                # durable even though the caller receives an exception.
                raise IdempotencyUnknownError(key, lease_expired_reason)
            # Pending reservation owned by another caller: poll until terminal
            # or until the record is released/removed.
            await asyncio.sleep(self.poll_interval)

    def peek(self, key: str):
        """Return a non-mutating ``(status, outcome)`` snapshot for *key*.

        Used by the dispatcher to return terminal H2 outcomes before touching
        an approval token and to detect an in-flight pending reservation
        without blocking. ``status`` is one of ``missing``, ``pending``,
        ``completed``, ``failed``, or ``unknown``.
        """
        identity = self._identity(key)
        with self.store.transaction() as db:
            record = self.store.get(self.record_kind, identity, db)
            if record is None:
                return ("missing", None)
            if record.get("key") != key:
                raise StateConflict("idempotency key identity conflict")
            status = record.get("status")
            if status == "completed":
                return (
                    "completed",
                    IdempotencyOutcome(owner=False, result=record.get("result")),
                )
            if status == "failed":
                return (
                    "failed",
                    IdempotencyOutcome(
                        owner=False, error=self._error_from_record(record)
                    ),
                )
            if status == "unknown":
                return (
                    "unknown",
                    IdempotencyOutcome(
                        owner=False,
                        error=_unknown_error(key, record),
                        unknown=True,
                    ),
                )
            if status == "pending":
                return ("pending", None)
            raise StateConflict("unsupported idempotency record state")

    async def complete(self, key: str, result: Any) -> None:
        """Persist the terminal result for a reservation owned by this instance.

        Results must be JSON-compatible because they are stored in the
        ControlStore ``records`` table. A non-serializable or oversized result is
        recorded as a terminal failure (so waiters do not hang) and re-raised to
        the owner. Completing an already-terminal record is a no-op, matching
        ``InMemoryIdempotencyStore``.
        """
        identity = self._identity(key)
        try:
            dumps(result)
        except (TypeError, ValueError) as exc:
            try:
                await self.fail(key, exc)
            except (KeyError, StateConflict):
                pass
            raise
        try:
            lease_expired_reason: Optional[str] = None
            with self.store.transaction() as db:
                record = self.store.get(self.record_kind, identity, db)
                if record is None:
                    raise KeyError(f"No reserved idempotency key `{key}`.")
                if record.get("key") != key:
                    raise StateConflict("idempotency key identity conflict")
                status = record.get("status")
                if status in ("completed", "failed"):
                    return
                if status == "unknown":
                    raise StateConflict(
                        "idempotency outcome is unknown; reconcile it before completing"
                    )
                if status != "pending":
                    raise StateConflict("unsupported idempotency record state")
                if record.get("owner") != self._instance:
                    raise StateConflict(
                        "idempotency reservation is owned by another execution"
                    )
                now = time.time()
                if self.lease_seconds is not None and self._expired(record, now):
                    # Fencing: an expired owner may not commit a terminal
                    # result. Move the record to unknown for reconciliation.
                    lease_expired_reason = self._lease_expired_reason(record)
                    self._apply_unknown(record, lease_expired_reason, now)
                    lease_expired_reason = record["unknown_reason"]
                    self.store.put(self.record_kind, record, db)
                else:
                    record["status"] = "completed"
                    record["result"] = result
                    record.pop("error", None)
                    record["updated_at"] = now
                    self.store.put(self.record_kind, record, db)
            if lease_expired_reason is not None:
                raise StateConflict(
                    "idempotency reservation lease expired; outcome is unknown "
                    "and requires reconciliation"
                )
        except ValueError as exc:
            # ControlStore.put rejects records above 2 MiB. Cache that terminal
            # failure so waiters do not block forever, then re-raise.
            try:
                await self.fail(key, exc)
            except (KeyError, StateConflict):
                pass
            raise

    async def fail(self, key: str, error: BaseException) -> None:
        """Persist a terminal error for a reservation owned by this instance.

        Failing an already-terminal record is a no-op, matching
        ``InMemoryIdempotencyStore``.
        """
        if not isinstance(error, BaseException):
            raise TypeError("error must be an exception instance")
        identity = self._identity(key)
        payload = _error_payload(error)
        lease_expired_reason: Optional[str] = None
        with self.store.transaction() as db:
            record = self.store.get(self.record_kind, identity, db)
            if record is None:
                raise KeyError(f"No reserved idempotency key `{key}`.")
            if record.get("key") != key:
                raise StateConflict("idempotency key identity conflict")
            status = record.get("status")
            if status in ("completed", "failed"):
                return
            if status == "unknown":
                raise StateConflict(
                    "idempotency outcome is unknown; reconcile it before failing"
                )
            if status != "pending":
                raise StateConflict("unsupported idempotency record state")
            if record.get("owner") != self._instance:
                raise StateConflict(
                    "idempotency reservation is owned by another execution"
                )
            now = time.time()
            if self.lease_seconds is not None and self._expired(record, now):
                # Fencing: an expired owner may not commit a terminal failure.
                lease_expired_reason = self._lease_expired_reason(record)
                self._apply_unknown(record, lease_expired_reason, now)
                lease_expired_reason = record["unknown_reason"]
                self.store.put(self.record_kind, record, db)
            else:
                record["status"] = "failed"
                record["error"] = payload
                record.pop("result", None)
                record["updated_at"] = now
                self.store.put(self.record_kind, record, db)
        if lease_expired_reason is not None:
            raise StateConflict(
                "idempotency reservation lease expired; outcome is unknown "
                "and requires reconciliation"
            )

    async def mark_unknown(self, key: str, reason: Optional[str] = None) -> None:
        """Persist an ``unknown`` outcome for *key*.

        Pending reservations may be marked unknown by their owner (for example
        after an execution timeout/crash) or by a recovery process that found a
        stale pending reservation after a process restart. Marking an already
        unknown key is idempotent. Completed/failed records cannot become
        unknown, and an unknown record can only be resolved through
        :meth:`reconcile`.
        """
        reason_text = _unknown_reason(reason)
        identity = self._identity(key)
        with self.store.transaction() as db:
            record = self.store.get(self.record_kind, identity, db)
            if record is None:
                raise KeyError(f"No idempotency key `{key}` to mark unknown.")
            if record.get("key") != key:
                raise StateConflict("idempotency key identity conflict")
            status = record.get("status")
            if status in ("completed", "failed"):
                raise StateConflict(
                    "completed or failed idempotency outcomes cannot be marked unknown"
                )
            if status == "unknown":
                if reason_text and record.get("unknown_reason") != reason_text:
                    record["unknown_reason"] = reason_text
                    record["updated_at"] = time.time()
                    self.store.put(self.record_kind, record, db)
                return
            if status != "pending":
                raise StateConflict("unsupported idempotency record state")
            record["status"] = "unknown"
            record["unknown_reason"] = reason_text
            record.pop("result", None)
            record.pop("error", None)
            record.pop("expires_at", None)
            record["updated_at"] = time.time()
            self.store.put(self.record_kind, record, db)

    async def reconcile(
        self,
        key: str,
        *,
        status: str,
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Resolve an ``unknown`` key to ``completed`` or ``failed``.

        This is the manual/programmatic reconciliation entry point. It is
        allowed from any store instance (including after a restart). Only
        records in the ``unknown`` state may be reconciled; reconciling a
        pending/completed/failed record raises :class:`StateConflict`.
        """
        if status not in ("completed", "failed"):
            raise ValueError("reconcile status must be `completed` or `failed`")
        if status == "completed":
            if error is not None:
                raise ValueError("completed reconciliation must not include an error")
            error_payload = None
            # Validate JSON compatibility before opening the write transaction;
            # an invalid reconciliation leaves the record unknown.
            dumps(result)
        else:
            if not isinstance(error, BaseException):
                raise TypeError(
                    "failed reconciliation requires an exception instance as error"
                )
            error_payload = _error_payload(error)
        identity = self._identity(key)
        with self.store.transaction() as db:
            record = self.store.get(self.record_kind, identity, db)
            if record is None:
                raise KeyError(f"No idempotency key `{key}` to reconcile.")
            if record.get("key") != key:
                raise StateConflict("idempotency key identity conflict")
            if record.get("status") != "unknown":
                raise StateConflict("only unknown idempotency outcomes can be reconciled")
            if status == "completed":
                record["status"] = "completed"
                record["result"] = result
                record.pop("error", None)
            else:
                record["status"] = "failed"
                record["error"] = error_payload
                record.pop("result", None)
            record.pop("unknown_reason", None)
            record.pop("expires_at", None)
            now = time.time()
            record["reconciled_at"] = now
            record["updated_at"] = now
            self.store.put(self.record_kind, record, db)

    def unknown_keys(self, *, limit: int = 1000) -> List[str]:
        """Return keys in this store scope currently awaiting reconciliation."""
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer between 1 and 10000")
        keys: List[str] = []
        for record in self.store.scan(
            self.record_kind,
            self.scope,
            filters={"status": ("unknown",)},
            batch_size=min(limit, 1000),
        ):
            key = record.get("key")
            if isinstance(key, str):
                keys.append(key)
                if len(keys) >= limit:
                    break
        return keys

    async def release(self, key: str) -> None:
        """Discard a pending reservation owned by this store instance.

        Only the instance that created the pending reservation may release it;
        another instance/connection attempting to release an in-flight
        reservation raises :class:`StateConflict` and deletes nothing.
        Terminal (completed/failed) and unknown records are never removed.
        Releasing a missing or non-pending key is a no-op.
        """
        identity = self._identity(key)
        with self.store.transaction() as db:
            record = self.store.get(self.record_kind, identity, db)
            if record is None or record.get("status") != "pending":
                return
            if record.get("owner") != self._instance:
                raise StateConflict(
                    "idempotency reservation is owned by another execution"
                )
            deleted = db.execute(
                "DELETE FROM records WHERE kind=? AND id=? AND revision=?",
                (self.record_kind, identity, record["revision"]),
            )
            if deleted.rowcount != 1:
                raise StateConflict("idempotency reservation changed during release")


# Explicit alias for callers that prefer a storage-oriented name.
PersistentIdempotencyStore = ControlStoreIdempotencyStore
