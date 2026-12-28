"""AegisAgent execution service: queued SQLite-backed runs + optional HTTP API.

Core service pieces import without FastAPI installed.  ``create_app`` lazily
imports the optional FastAPI dependency (install ``aegis-agent-harness[api]``).
"""

from __future__ import annotations

from .approvals import (
    APPROVAL_TIMEOUT_ENV_VARS,
    DEFAULT_APPROVAL_POLL_INTERVAL,
    DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    ApprovalRejectedError,
    ApprovalTimeoutError,
    ToolApprovalGate,
    read_approval_timeout_env,
)
from .execution import DEFAULT_CANCEL_REASON, ExecutionService
from .models import (
    APPROVAL_STATUS_APPROVED,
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
    TERMINAL_EVENT_TYPES,
    TERMINAL_STATUSES,
    normalize_approval_decision,
)
from .runner import AegisAgentRunner, RunCancelled, Runner, extract_query
from .store import (
    DEFAULT_HEARTBEAT_TTL_SECONDS,
    RESTART_UNKNOWN_ERROR,
    STALE_HEARTBEAT_ERROR,
    SQLiteRunStore,
)


def create_app(*args, **kwargs):
    """Lazily create the FastAPI app (requires the optional ``fastapi`` extra)."""

    try:
        from .app import create_app as _create_app
    except ImportError as exc:
        raise ImportError(
            "FastAPI is required for aegis_agent.service.create_app; install the "
            "optional dependency with `pip install 'aegis-agent-harness[api]'` "
            "or `uv pip install fastapi`."
        ) from exc
    return _create_app(*args, **kwargs)


__all__ = [
    "APPROVAL_STATUS_APPROVED",
    "APPROVAL_STATUS_PENDING",
    "APPROVAL_STATUS_REJECTED",
    "APPROVAL_TIMEOUT_ENV_VARS",
    "ApprovalConflictError",
    "ApprovalNotFoundError",
    "ApprovalRecord",
    "ApprovalRejectedError",
    "ApprovalTimeoutError",
    "DEFAULT_APPROVAL_POLL_INTERVAL",
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "DEFAULT_CANCEL_REASON",
    "DEFAULT_HEARTBEAT_TTL_SECONDS",
    "EVENT_SCHEMA_VERSION",
    "EventCursorError",
    "ExecutionService",
    "IdempotencyConflictError",
    "AegisAgentRunner",
    "RESTART_UNKNOWN_ERROR",
    "RunCancelled",
    "RunEvent",
    "RunLimitExceededError",
    "RunRecord",
    "RunStatus",
    "Runner",
    "SQLiteRunStore",
    "STALE_HEARTBEAT_ERROR",
    "TERMINAL_EVENT_TYPES",
    "TERMINAL_STATUSES",
    "ToolApprovalGate",
    "create_app",
    "extract_query",
    "normalize_approval_decision",
    "read_approval_timeout_env",
]