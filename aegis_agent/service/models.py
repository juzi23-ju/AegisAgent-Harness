"""Run records and lifecycle statuses for the AegisAgent execution service."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

EVENT_SCHEMA_VERSION = 1
APPROVAL_STATUS_PENDING = "pending"
APPROVAL_STATUS_APPROVED = "approved"
APPROVAL_STATUS_REJECTED = "rejected"
APPROVAL_STATUS_EXPIRED = "expired"
TERMINAL_EVENT_TYPES = frozenset(
    {"run.succeeded", "run.failed", "run.cancelled", "run.unknown"}
)


class RunStatus(str, Enum):
    """Lifecycle states of a service run."""

    queued = "queued"
    running = "running"
    waiting_approval = "waiting_approval"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    unknown = "unknown"

    # Upper-case aliases for callers that prefer constant-style access.
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


TERMINAL_STATUSES = frozenset(
    {RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled, RunStatus.unknown}
)
_TERMINAL_STATUS_VALUES = frozenset(status.value for status in TERMINAL_STATUSES)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with timezone information."""

    return datetime.now(timezone.utc).isoformat()


def json_dumps(value: Any) -> str:
    """Serialize a run payload for storage without failing on custom objects."""

    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def json_loads(text: str | None) -> Any:
    """Decode a stored JSON payload, falling back to the raw text."""

    if text is None:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


@dataclass(frozen=True)
class RunRecord:
    """A persisted run row."""

    id: str
    status: RunStatus
    input: Any
    result: Any = None
    error: str | None = None
    idempotency_key: str | None = None
    created_at: str = ""
    updated_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    owner: str | None = None
    instance_id: str | None = None
    heartbeat_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for the HTTP API."""

        status = self.status.value if isinstance(self.status, RunStatus) else str(self.status)
        return {
            "id": self.id,
            "idempotency_key": self.idempotency_key,
            "status": status,
            "input": self.input,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass(frozen=True)
class RunEvent:
    """A persisted, per-run sequential lifecycle event."""

    run_id: str
    seq: int
    type: str
    created_at: str
    payload: Any = None
    schema_version: int = EVENT_SCHEMA_VERSION

    @property
    def status(self) -> str | None:
        if isinstance(self.payload, Mapping):
            value = self.payload.get("status")
            return str(value) if value is not None else None
        return None

    @property
    def is_terminal(self) -> bool:
        if self.type in TERMINAL_EVENT_TYPES:
            return True
        return self.type.startswith("run.") and self.status in _TERMINAL_STATUS_VALUES

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seq": self.seq,
            "type": self.type,
            "created_at": self.created_at,
            "payload": self.payload,
            "schema_version": self.schema_version,
        }

    def to_sse_data(self) -> dict[str, Any]:
        """Envelope for the SSE ``data:`` line.

        Core envelope fields are always present; mapping payload keys are also
        exposed at the top level for straightforward consumption.
        """

        data: dict[str, Any] = {
            "run_id": self.run_id,
            "seq": self.seq,
            "type": self.type,
            "created_at": self.created_at,
            "schema_version": self.schema_version,
            "payload": self.payload,
        }
        if isinstance(self.payload, Mapping):
            for key, value in self.payload.items():
                data.setdefault(str(key), value)
        return data


@dataclass(frozen=True)
class ApprovalRecord:
    """A persisted approval request and its first decision result."""

    run_id: str
    approval_id: str
    status: str
    request: dict[str, Any]
    decision: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = ""
    decided_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "approval_id": self.approval_id,
            "status": self.status,
            "request": self.request,
            "decision": self.decision,
            "result": self.result,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
        }


class EventCursorError(ValueError):
    """Raised when a client event cursor is invalid, expired or unavailable."""


class ApprovalNotFoundError(LookupError):
    """Raised when an approval (or its run) does not exist."""


class ApprovalConflictError(RuntimeError):
    """Raised when an approval was already decided with the opposite decision."""

    def __init__(self, record: ApprovalRecord | None = None, message: str | None = None):
        if message is None:
            existing = record.decision if record is not None else None
            message = f"approval already decided as {existing!r}"
        super().__init__(message)
        self.record = record


class IdempotencyConflictError(RuntimeError):
    """Raised when the same owner reuses an idempotency key with a different input."""

    def __init__(
            self,
            message: str,
            *,
            existing_run_id: str | None = None,
            idempotency_key: str | None = None,
    ):
        super().__init__(message)
        self.existing_run_id = existing_run_id
        self.idempotency_key = idempotency_key


class RunLimitExceededError(RuntimeError):
    """Raised when submitting a run would exceed active or queued run limits."""

    def __init__(
            self,
            message: str,
            *,
            kind: str | None = None,
            current: int | None = None,
            limit: int | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.current = current
        self.limit = limit


def normalize_approval_decision(value: Any) -> str:
    """Normalize approve/reject synonyms to ``"approve"`` or ``"reject"``."""

    if not isinstance(value, str):
        raise ValueError("decision must be 'approve' or 'reject'")
    normalized = value.strip().lower()
    if normalized in {"approve", "approved"}:
        return "approve"
    if normalized in {"reject", "rejected"}:
        return "reject"
    raise ValueError("decision must be 'approve' or 'reject'")


__all__ = [
    "APPROVAL_STATUS_APPROVED",
    "APPROVAL_STATUS_EXPIRED",
    "APPROVAL_STATUS_PENDING",
    "APPROVAL_STATUS_REJECTED",
    "ApprovalConflictError",
    "ApprovalNotFoundError",
    "ApprovalRecord",
    "EVENT_SCHEMA_VERSION",
    "EventCursorError",
    "IdempotencyConflictError",
    "RunEvent",
    "RunLimitExceededError",
    "RunRecord",
    "RunStatus",
    "TERMINAL_EVENT_TYPES",
    "TERMINAL_STATUSES",
    "json_dumps",
    "json_loads",
    "normalize_approval_decision",
    "utc_now",
]