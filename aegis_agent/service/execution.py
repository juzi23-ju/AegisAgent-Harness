"""Queued execution service with injectable runners and cooperative cancel."""

from __future__ import annotations

import builtins
import math
import os
import queue
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from ..cancellation import CancellationToken, accepts_keyword
from ..env import env_candidates, get_env
from ..security import ApprovalService, SecurityContext
from .approvals import (
    DEFAULT_APPROVAL_POLL_INTERVAL,
    ApprovalRejectedError,
    ApprovalTimeoutError,
    ToolApprovalGate,
    read_approval_timeout_env,
)
from .models import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_REJECTED,
    EVENT_SCHEMA_VERSION,
    TERMINAL_STATUSES,
    ApprovalRecord,
    RunEvent,
    RunLimitExceededError,
    RunRecord,
    RunStatus,
    normalize_approval_decision,
)
from .runner import AegisAgentRunner, RunCancelled, Runner
from .store import DEFAULT_HEARTBEAT_TTL_SECONDS, SQLiteRunStore

DEFAULT_CANCEL_REASON = "cancelled by request"
DEFAULT_MAX_ACTIVE_RUNS = 4
DEFAULT_MAX_QUEUED_RUNS = 16
DEFAULT_CLAIM_RETRY_INTERVAL = 0.02
HEARTBEAT_TTL_ENV_VARS = (
    "AEGIS_RUN_HEARTBEAT_TTL",
    "AEGIS_RUN_HEARTBEAT_TTL_SECONDS",
    "AEGIS_SERVICE_HEARTBEAT_TTL",
    "AEGIS_HEARTBEAT_TTL",
)


def _read_limit_env(name: str, default: int) -> int:
    raw = get_env(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    if value < 0:
        return default
    return value


def _read_heartbeat_ttl_env(
        default: float = DEFAULT_HEARTBEAT_TTL_SECONDS,
) -> float:
    for name in env_candidates(HEARTBEAT_TTL_ENV_VARS):
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        try:
            value = float(raw.strip())
        except ValueError:
            return default
        if not math.isfinite(value) or value <= 0:
            return default
        return value
    return default


def _validate_positive_number(name: str, value: Any) -> float:
    if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _validate_limit(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


_SAFE_ERROR_PREFIXES = ("[LA-", "MCP ")
_SAFE_ERROR_MAX_LENGTH = 300


def _safe_error_first_line(value: Any) -> str | None:
    """Return a whitelisted first line for safe-prefixed error text."""

    if not isinstance(value, str) or not value.startswith(_SAFE_ERROR_PREFIXES):
        return None
    lines = value.splitlines()
    first_line = lines[0] if lines else value
    return first_line[:_SAFE_ERROR_MAX_LENGTH]


def _format_result_error(value: Any) -> str:
    """Sanitize a runner result dict's error before it is persisted."""

    safe = _safe_error_first_line(value)
    if safe is not None:
        return safe
    return "RuntimeError: execution failed"


def _safe_exception_message(exc: BaseException) -> str | None:
    if isinstance(exc, ApprovalRejectedError):
        return (
            f"{type(exc).__name__}: approval `{exc.approval_id}` for tool "
            f"`{exc.tool_name}` was rejected; the tool was not executed"
        )
    if isinstance(exc, ApprovalTimeoutError):
        return (
            f"{type(exc).__name__}: approval `{exc.approval_id}` for tool "
            f"`{exc.tool_name}` timed out; the tool was not executed"
        )
    safe = _safe_error_first_line(str(exc))
    if safe is not None:
        return safe
    group_type = getattr(builtins, "BaseExceptionGroup", None)
    if group_type is not None and isinstance(exc, group_type):
        for child in exc.exceptions:
            child_message = _safe_exception_message(child)
            if child_message is not None:
                return child_message
    return None


def _format_error(exc: BaseException) -> str:
    """Return a stable, sanitized stored-run error without raw exception text.

    Exception messages may contain credentials, filesystem paths, SQL, or
    other sensitive details.  Approval failures are reconstructed from their
    structured attributes (omitting the user-supplied rejection reason), and
    only explicitly safe-prefixed messages (``[LA-`` / ``MCP ``) pass through
    their first line, including when nested in an exception group.
    """

    safe = _safe_exception_message(exc)
    if safe is not None:
        return safe
    return f"{type(exc).__name__}: execution failed"


class ExecutionService:
    """Accept queued run submissions and execute them with a runner.

    * Runs and their lifecycle are persisted in SQLite by :class:`SQLiteRunStore`.
    * ``runner`` defaults to :class:`AegisAgentRunner`, which adapts the
      existing synchronous ``AegisAgent.run``; tests inject a fake runner.
    * On startup, only ``running`` rows left by this same ``instance_id`` or
      whose ``heartbeat_at`` is missing/expired are reconciled to ``unknown``
      and never replayed automatically; another instance's fresh heartbeat is
      left untouched.  The default recovery threshold is 60 seconds and is
      configurable with ``AEGIS_RUN_HEARTBEAT_TTL`` (seconds); a periodic
      heartbeat thread refreshes this instance's running rows while they run.
      A separate periodic scan (interval ``reconcile_interval``, default
      ``heartbeat_ttl / 2`` capped at 30s) also recovers rows whose heartbeat
      expires or is missing during runtime to ``unknown`` with a
      ``run.unknown`` event, without touching fresh heartbeats from this or
      another instance.  Runs left in ``queued`` never started and are safely
      re-enqueued.
    * Submissions check ``max_active_runs`` / ``max_queued_runs`` and create the
      run atomically inside the store transaction; the worker queue is bounded
      to the queued limit, so a full queue raises :class:`RunLimitExceededError`
      (HTTP 429) instead of accumulating work.  A rejected submission leaves no
      record behind, so the same idempotency key can be retried.  Claiming a
      queued run also enforces ``max_active_runs`` atomically; runs over the
      limit stay ``queued`` until capacity is available.
    * Cancellation is cooperative and persisted cross-instance: queued runs are
      cancelled immediately and removed from the worker queue; cancelling a
      running/waiting run records a cancel request in the shared store before
      signalling any local :class:`CancellationToken`, so a request accepted by
      another service instance on the same database is observed by the
      executing instance on its next heartbeat tick (latency bounded by
      ``run_heartbeat_interval``), which cancels that run's local token and
      settles it as ``cancelled``.
    """

    def __init__(
            self,
            store: SQLiteRunStore | str | Path | None = None,
            runner: Runner | None = None,
            *,
            agent_factory: Callable[[], Any] | None = None,
            max_workers: int = 1,
            start: bool = True,
            cancel_wait: float = 1.0,
            approval_service: Any | None = None,
            event_buffer_size: int = 1000,
            instance_id: str | None = None,
            heartbeat_ttl: float | None = None,
            max_active_runs: int | None = None,
            max_queued_runs: int | None = None,
            run_heartbeat_interval: float | None = None,
            reconcile_interval: float | None = None,
            approval_timeout: float | None = None,
            approval_poll_interval: float = DEFAULT_APPROVAL_POLL_INTERVAL,
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if isinstance(store, SQLiteRunStore):
            self.store = store
        else:
            self.store = SQLiteRunStore(
                store if store is not None else ":memory:",
                event_buffer_size=event_buffer_size,
            )
        if approval_service is None:
            approval_service = ApprovalService()
        from .event_batcher import EventBatcher
        self.event_batcher = EventBatcher(self.store)
        if not callable(getattr(approval_service, "issue", None)):
            raise TypeError("approval_service must provide an issue() method")
        self.approval_service = approval_service
        self.runner: Runner = runner or AegisAgentRunner(agent_factory=agent_factory)
        self.max_workers = max_workers
        self.cancel_wait = max(0.0, float(cancel_wait))

        if instance_id is None:
            self.instance_id = f"instance_{uuid4().hex}"
        elif isinstance(instance_id, str) and instance_id.strip():
            self.instance_id = instance_id.strip()
        else:
            raise ValueError("instance_id must be a non-empty string or None")

        if heartbeat_ttl is None:
            self.heartbeat_ttl = _read_heartbeat_ttl_env()
        else:
            self.heartbeat_ttl = _validate_positive_number(
                "heartbeat_ttl", heartbeat_ttl
            )
        if run_heartbeat_interval is None:
            # Refresh at least three times per recovery window, capped at 10s.
            self.run_heartbeat_interval = max(
                0.01, min(10.0, self.heartbeat_ttl / 3.0)
            )
        else:
            self.run_heartbeat_interval = _validate_positive_number(
                "run_heartbeat_interval", run_heartbeat_interval
            )
        if reconcile_interval is None:
            # Scan at least twice per recovery window, capped at 30s.
            self.reconcile_interval = max(
                0.01, min(30.0, self.heartbeat_ttl / 2.0)
            )
        else:
            self.reconcile_interval = _validate_positive_number(
                "reconcile_interval", reconcile_interval
            )
        if approval_timeout is None:
            self.approval_timeout = read_approval_timeout_env()
        else:
            self.approval_timeout = _validate_positive_number(
                "approval_timeout", approval_timeout
            )
        self.approval_poll_interval = _validate_positive_number(
            "approval_poll_interval", approval_poll_interval
        )

        if max_active_runs is None:
            max_active_runs = _read_limit_env(
                "AEGIS_MAX_ACTIVE_RUNS", DEFAULT_MAX_ACTIVE_RUNS
            )
        else:
            max_active_runs = _validate_limit("max_active_runs", max_active_runs)
        if max_queued_runs is None:
            max_queued_runs = _read_limit_env(
                "AEGIS_MAX_QUEUED_RUNS", DEFAULT_MAX_QUEUED_RUNS
            )
        else:
            max_queued_runs = _validate_limit("max_queued_runs", max_queued_runs)
        self.max_active_runs = int(max_active_runs)
        self.max_queued_runs = int(max_queued_runs)
        self._closed = False
        self._tokens: dict[str, CancellationToken] = {}
        self._tokens_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        self._heartbeat_thread: threading.Thread | None = None
        self._reconcile_thread: threading.Thread | None = None

        # Reconcile before accepting any new work: only running leftovers that
        # belong to this same instance identity or whose heartbeat is missing /
        # expired become unknown (no blind replay); other instances' live
        # heartbeats are left untouched.  Queued leftovers never executed and
        # can be resumed safely.
        self.reconciled = self.store.reconcile_on_startup(
            instance_id=self.instance_id,
            heartbeat_ttl=self.heartbeat_ttl,
        )
        initial_queued = self.store.list_queued_ids()
        queue_capacity = self.max_queued_runs if self.max_queued_runs > 0 else 0
        if queue_capacity > 0:
            # Existing queued rows may predate a lowered limit; keep them
            # enqueueable at startup while new submissions remain bounded.
            queue_capacity = max(queue_capacity, len(initial_queued))
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=queue_capacity)
        self._stop = threading.Event()
        for run_id in initial_queued:
            self._queue.put_nowait(run_id)
        if start:
            self.start()

    # -- submission / query -------------------------------------------------

    def submit(
            self,
            input_value: Any,
            idempotency_key: str | None = None,
            owner: str | None = None,
    ) -> RunRecord:
        """Idempotently create a queued run; duplicate keys reuse the same run.

        Limit checks and run creation happen atomically under the service
        submission lock and the store's write transaction; the bounded queue is
        filled only after the run was accepted, so a full queue raises
        :class:`RunLimitExceededError` instead of accumulating work.
        """

        with self._state_lock:
            if self._closed:
                raise RuntimeError("execution service is closed")
            record, created = self.store.create_run(
                input_value,
                idempotency_key,
                owner=owner,
                max_active_runs=self.max_active_runs,
                max_queued_runs=self.max_queued_runs,
            )
            if created:
                try:
                    self._queue.put_nowait(record.id)
                except queue.Full as exc:
                    # Roll back the just-created queued row so a 429 response
                    # does not pollute the idempotency key: a retry with the
                    # same key and input must create a fresh run.
                    self.store.delete_run(record.id)
                    queued = len(self.store.list_queued_ids())
                    raise RunLimitExceededError(
                        "queued run limit exceeded: "
                        f"queued={queued}, limit={self.max_queued_runs} "
                        "(AEGIS_MAX_QUEUED_RUNS)",
                        kind="queued",
                        current=queued,
                        limit=self.max_queued_runs,
                    ) from exc
            return record

    def get(self, run_id: str) -> RunRecord | None:
        return self.store.get_run(run_id)

    def get_by_idempotency_key(
            self,
            idempotency_key: str | None,
            owner: str | None = None,
    ) -> RunRecord | None:
        return self.store.get_by_idempotency_key(idempotency_key, owner=owner)

    def list(self, status: RunStatus | str | None = None) -> list[RunRecord]:
        return self.store.list_runs(status)

    # -- events -------------------------------------------------------------

    def append_event(
            self,
            run_id: str,
            event_type: str,
            payload: Any = None,
            *,
            schema_version: int = EVENT_SCHEMA_VERSION,
    ) -> RunEvent | None:
        return self.event_batcher.append(
            run_id, event_type, payload, schema_version=schema_version
        )

    def list_events(self, run_id: str, after: int = 0, limit: int = 100) -> list[RunEvent]:
        return self.store.list_events(run_id, after=after, limit=limit)

    def latest_event_seq(self, run_id: str) -> int:
        return self.store.latest_event_seq(run_id)

    def validate_event_cursor(self, run_id: str, cursor: int) -> None:
        self.store.validate_event_cursor(run_id, cursor)

    # -- approvals ----------------------------------------------------------

    def create_approval(
            self,
            run_id: str,
            approval_id: str | None = None,
            *,
            operation: str = "manual.approval",
            arguments: Mapping[str, Any] | None = None,
            context: SecurityContext | Mapping[str, Any] | None = None,
            metadata: Mapping[str, Any] | None = None,
            reason: str | None = None,
            tool_name: str | None = None,
            tool_version: str | None = None,
            idempotency_key: str | None = None,
            expires_at: str | None = None,
    ) -> ApprovalRecord | None:
        """Register a pending human approval backed by the H3 ApprovalService.

        Returns ``None`` when the run does not exist.  The security context
        defaults to a service identity bound to ``run_id``; a caller-provided
        context is preserved untouched so H3 token verification semantics do
        not change.

        Optional ``tool_name``/``tool_version``/``idempotency_key`` values are
        stored as the approval's tool binding and passed to
        :meth:`ApprovalService.issue` when the approval is granted, so the
        issued H3 token is bound to the exact tool invocation and H2
        idempotency key that requested it.  Callers that omit them keep the
        previous token issuance behavior unchanged.
        """

        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("operation must be a non-empty string")
        if arguments is not None and not isinstance(arguments, Mapping):
            raise TypeError("arguments must be a mapping or None")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        for field_name, field_value in (
            ("tool_name", tool_name),
            ("tool_version", tool_version),
            ("idempotency_key", idempotency_key),
            ("expires_at", expires_at),
        ):
            if field_value is not None and (
                not isinstance(field_value, str) or not field_value.strip()
            ):
                raise ValueError(f"{field_name} must be a non-empty string or None")
        if context is None:
            resolved_context = SecurityContext(user_id="service", run_id=run_id)
        elif isinstance(context, SecurityContext):
            resolved_context = context
        elif isinstance(context, Mapping):
            resolved_context = SecurityContext.from_dict(context)
        else:
            raise TypeError("context must be a SecurityContext, mapping or None")
        request_payload: dict[str, Any] = {
            "operation": operation,
            "arguments": dict(arguments or {}),
            "context": resolved_context.to_dict(),
            "metadata": dict(metadata or {}),
            "reason": reason,
            "tool_binding": {
                "tool_name": tool_name,
                "tool_version": tool_version,
                "idempotency_key": idempotency_key,
            },
        }
        if expires_at is not None:
            request_payload["expires_at"] = expires_at
        return self.store.create_approval(
            run_id, approval_id, request=request_payload
        )

    def get_approval(self, run_id: str, approval_id: str) -> ApprovalRecord | None:
        return self.store.get_approval(run_id, approval_id)

    def expire_approval(
            self,
            run_id: str,
            approval_id: str,
            reason: str | None = None,
    ) -> ApprovalRecord | None:
        """Expire a pending approval without issuing any token."""

        return self.store.expire_approval(run_id, approval_id, reason=reason)

    def request_tool_approval(
            self,
            run_id: str,
            approval_id: str,
            *,
            tool_name: str,
            arguments: Mapping[str, Any] | None = None,
            context: SecurityContext | Mapping[str, Any] | None = None,
            metadata: Mapping[str, Any] | None = None,
            reason: str | None = None,
            tool_version: str | None = None,
            idempotency_key: str | None = None,
            expires_at: str | None = None,
    ) -> ApprovalRecord | None:
        """Create a tool approval and move the running run to ``waiting_approval``.

        Returns ``None`` when the run does not exist.  Raises ``RuntimeError``
        when the approval was created but the run is no longer running and
        could not enter ``waiting_approval``.
        """

        record = self.create_approval(
            run_id,
            approval_id,
            operation=tool_name,
            arguments=arguments,
            context=context,
            metadata=metadata,
            reason=reason,
            tool_name=tool_name,
            tool_version=tool_version,
            idempotency_key=idempotency_key,
            expires_at=expires_at,
        )
        if record is None:
            return None
        waiting = self.store.mark_waiting_approval(
            run_id, approval_id, tool_name
        )
        if waiting is None:
            raise RuntimeError(
                f"run `{run_id}` cannot wait for approval `{approval_id}`: "
                "it is not running"
            )
        return record

    def resume_after_approval(
            self,
            run_id: str,
            approval_id: str,
    ) -> RunRecord | None:
        """Move a ``waiting_approval`` run back to ``running`` after approval."""

        return self.store.resume_running(
            run_id, approval_id=approval_id, decision="approve"
        )

    def decide_approval(
            self,
            run_id: str,
            approval_id: str,
            decision: str,
            *,
            reason: str | None = None,
            actor: str | None = None,
            claimed_actor: str | None = None,
    ) -> tuple[ApprovalRecord, bool]:
        """Approve or reject a pending approval; repeated decisions are idempotent.

        On approval, an H3 :class:`ApprovalService` token is issued once and
        stored in the original decision result.  Repeating the same decision
        returns that stored result unchanged; the opposite decision raises
        :class:`ApprovalConflictError`.  The H3 service is only asked to issue;
        its existing verification/consumption semantics are untouched.

        ``actor`` is the trusted deciding identity supplied by the caller (the
        HTTP layer passes the authenticated subject); direct calls keep their
        trusted-boundary semantics.  ``claimed_actor`` records an unverified
        actor value from a request body for audit only and never determines
        the deciding identity.
        """

        normalized = normalize_approval_decision(decision)

        def _build_result(
                record: ApprovalRecord,
                normalized_decision: str,
                now: str,
        ) -> dict[str, Any]:
            request_payload = record.request if isinstance(record.request, Mapping) else {}
            raw_context = request_payload.get("context")
            if isinstance(raw_context, Mapping):
                context = SecurityContext.from_dict(raw_context)
            else:
                context = SecurityContext(user_id="service", run_id=run_id)
            operation = request_payload.get("operation") or "manual.approval"
            arguments = request_payload.get("arguments") or {}
            if not isinstance(arguments, Mapping):
                arguments = {}
            metadata = dict(request_payload.get("metadata") or {})
            metadata.update({"run_id": run_id, "approval_id": approval_id})
            status = (
                APPROVAL_STATUS_APPROVED
                if normalized_decision == "approve"
                else APPROVAL_STATUS_REJECTED
            )
            result: dict[str, Any] = {
                "run_id": run_id,
                "approval_id": approval_id,
                "status": status,
                "decision": normalized_decision,
                "reason": reason
                if reason is not None
                else request_payload.get("reason"),
                "actor": actor,
                "claimed_actor": claimed_actor,
                "decided_at": now,
            }
            if normalized_decision == "approve":
                issue_kwargs: dict[str, Any] = {}
                tool_binding = request_payload.get("tool_binding")
                if isinstance(tool_binding, Mapping):
                    for key in ("tool_name", "tool_version", "idempotency_key"):
                        value = tool_binding.get(key)
                        if isinstance(value, str) and value.strip():
                            issue_kwargs[key] = value
                token = self.approval_service.issue(
                    str(operation),
                    dict(arguments),
                    context,
                    metadata=metadata,
                    **issue_kwargs,
                )
                token_dict = (
                    token.to_dict() if hasattr(token, "to_dict") else dict(token)
                )
                result["token"] = token_dict
                result["token_id"] = (
                    token_dict.get("token_id")
                    if isinstance(token_dict, Mapping)
                    else getattr(token, "token_id", None)
                )
            else:
                result["token"] = None
                result["token_id"] = None
            return result

        return self.store.decide_approval(
            run_id,
            approval_id,
            normalized,
            result_builder=_build_result,
        )

    def wait_for_terminal(
            self,
            run_id: str,
            timeout: float = 5.0,
            poll_interval: float = 0.01,
    ) -> RunRecord | None:
        """Wait until a run reaches a terminal status or timeout expires."""

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            record = self.store.get_run(run_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return record
            if time.monotonic() >= deadline:
                return record
            time.sleep(poll_interval)

    # -- cancellation -------------------------------------------------------

    def cancel(
            self,
            run_id: str,
            reason: str = DEFAULT_CANCEL_REASON,
            wait_timeout: float | None = None,
    ) -> RunRecord | None:
        """Cooperatively cancel a run.

        Queued runs transition to ``cancelled`` immediately.  Running runs get
        a persisted cancel request recorded in the store before their local
        token (if any) is cancelled, so the executing instance observes the
        request even when it is another service instance; the call waits up to
        ``wait_timeout`` (default ``cancel_wait``) for the run to settle, then
        returns the latest record.  Unknown run ids return ``None``.
        """

        timeout = self.cancel_wait if wait_timeout is None else max(0.0, wait_timeout)
        deadline = time.monotonic() + timeout
        while True:
            record = self.store.get_run(run_id)
            if record is None:
                return None
            if record.status is RunStatus.queued:
                updated = self.store.cancel_queued(run_id, reason)
                if updated is not None:
                    # Free the bounded queue slot and make sure the cancelled
                    # id cannot be picked up by a later worker.
                    self._remove_from_queue(run_id)
                    return updated
                # Lost a race with the worker claiming the run; re-inspect.
                time.sleep(0.001)
                continue
            if record.status in (
                    RunStatus.running, RunStatus.waiting_approval
            ):
                # Persist the request first so another instance executing the
                # run can observe it even when this instance has no local token.
                requested = self.store.request_cancel(run_id, reason)
                if requested is None:
                    # Lost a race (finished/terminal transition); re-inspect.
                    time.sleep(0.001)
                    continue
                with self._tokens_lock:
                    token = self._tokens.get(run_id)
                if token is not None:
                    token.cancel(reason)
                while time.monotonic() < deadline:
                    current = self.store.get_run(run_id)
                    if current is None or current.status not in (
                            RunStatus.running, RunStatus.waiting_approval
                    ):
                        return current
                    time.sleep(0.01)
                return self.store.get_run(run_id)
            # Already terminal (succeeded/failed/cancelled/unknown).
            return record

    # -- worker lifecycle ---------------------------------------------------

    def start(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("execution service is closed")
            if (
                    any(thread.is_alive() for thread in self._threads)
                    or (
                        self._heartbeat_thread is not None
                        and self._heartbeat_thread.is_alive()
                    )
                    or (
                        self._reconcile_thread is not None
                        and self._reconcile_thread.is_alive()
                    )
            ):
                return
            self._stop.clear()
            self._threads = []
            for index in range(self.max_workers):
                thread = threading.Thread(
                    target=self._worker_loop,
                    name=f"aegis-agent-service-worker-{index}",
                    daemon=True,
                )
                thread.start()
                self._threads.append(thread)
            heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="aegis-agent-service-heartbeat",
                daemon=True,
            )
            self._heartbeat_thread = heartbeat_thread
            heartbeat_thread.start()
            reconcile_thread = threading.Thread(
                target=self._reconcile_loop,
                name="aegis-agent-service-reconcile",
                daemon=True,
            )
            self._reconcile_thread = reconcile_thread
            reconcile_thread.start()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            with self._tokens_lock:
                for token in self._tokens.values():
                    token.cancel("service shutting down")
            for _ in self._threads:
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    # Workers also observe _stop, so a full bounded queue must
                    # not deadlock shutdown.
                    pass
            threads = list(self._threads)
            self._threads = []
            heartbeat_thread = self._heartbeat_thread
            self._heartbeat_thread = None
            reconcile_thread = self._reconcile_thread
            self._reconcile_thread = None
        all_threads = list(threads)
        if heartbeat_thread is not None:
            all_threads.append(heartbeat_thread)
        if reconcile_thread is not None:
            all_threads.append(reconcile_thread)
        for thread in all_threads:
            if thread.is_alive():
                thread.join(timeout=2.0)
        if not any(thread.is_alive() for thread in all_threads):
            self.store.close()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.run_heartbeat_interval):
            try:
                self.store.touch_instance_heartbeats(self.instance_id)
                self._apply_persisted_cancels()
            except Exception:
                # Infrastructure errors must not kill the heartbeat thread.
                continue

    def _apply_persisted_cancels(self) -> None:
        """Cancel local tokens whose runs have a persisted cancel request."""

        try:
            with self._tokens_lock:
                run_ids = list(self._tokens)
            if not run_ids:
                return
            requests = self.store.get_cancel_requests(run_ids)
            for run_id, reason in requests.items():
                with self._tokens_lock:
                    token = self._tokens.get(run_id)
                if token is not None:
                    token.cancel(reason or DEFAULT_CANCEL_REASON)
        except Exception:
            # Observation failures must never raise into the heartbeat loop.
            return

    def _reconcile_loop(self) -> None:
        while not self._stop.wait(self.reconcile_interval):
            try:
                self.store.reconcile_stale_heartbeats(
                    heartbeat_ttl=self.heartbeat_ttl
                )
            except Exception:
                # Infrastructure errors must not kill the recovery scanner.
                continue

    def _remove_from_queue(self, run_id: str) -> bool:
        """Remove a queued run id from the bounded worker queue if present."""

        work_queue = self._queue
        with work_queue.mutex:
            try:
                work_queue.queue.remove(run_id)
            except ValueError:
                return False
            if work_queue.unfinished_tasks > 0:
                work_queue.unfinished_tasks -= 1
            work_queue.not_full.notify()
            return True

    def __enter__(self) -> "ExecutionService":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if item is not None:
                    self._process(item)
            except Exception:
                # Infrastructure errors must not kill the worker.  Runner
                # failures are already recorded inside _process.
                continue
            finally:
                self._queue.task_done()

    def _process(self, run_id: str) -> None:
        token = CancellationToken(run_id=run_id)
        with self._tokens_lock:
            self._tokens[run_id] = token
        try:
            record = self.store.get_run(run_id)
            if record is None or record.status is not RunStatus.queued:
                return
            while not self.store.claim_run(
                    run_id,
                    instance_id=self.instance_id,
                    max_active_runs=self.max_active_runs,
            ):
                current = self.store.get_run(run_id)
                if current is None or current.status is not RunStatus.queued:
                    return
                # Active limit reached: keep the run queued and retry once
                # capacity frees instead of dropping its queue item.
                if self._stop.wait(DEFAULT_CLAIM_RETRY_INTERVAL):
                    return
            # Honour a cancel request persisted between claim and runner start.
            self._apply_persisted_cancels()
            if token.cancelled:
                self.store.mark_cancelled(run_id, token.reason or DEFAULT_CANCEL_REASON)
                return
            gate = ToolApprovalGate(
                self,
                run_id=run_id,
                cancellation_token=token,
                timeout=self.approval_timeout,
                poll_interval=self.approval_poll_interval,
            )
            try:
                try:
                    if accepts_keyword(self.runner, "approval_hook"):
                        result = self.runner(
                            record.input, token, approval_hook=gate
                        )
                    else:
                        result = self.runner(record.input, token)
                finally:
                    # The runner is done before its terminal state is published.
                    # Retire the active token now so close() cannot cancel a
                    # completed run during the worker's subsequent cleanup.
                    # Persisted cancel requests still win in the store transaction.
                    with self._tokens_lock:
                        if self._tokens.get(run_id) is token:
                            del self._tokens[run_id]
            except Exception as exc:
                if token.cancelled or isinstance(exc, RunCancelled):
                    self.store.mark_cancelled(
                        run_id, token.reason or DEFAULT_CANCEL_REASON
                    )
                else:
                    self.store.mark_failed(run_id, _format_error(exc))
                return
            if token.cancelled:
                self.store.mark_cancelled(run_id, token.reason or DEFAULT_CANCEL_REASON)
            elif isinstance(result, dict) and result.get("error"):
                self.store.mark_failed(
                    run_id, _format_result_error(result.get("error"))
                )
            else:
                self.store.mark_succeeded(run_id, result)
        finally:
            with self._tokens_lock:
                if self._tokens.get(run_id) is token:
                    del self._tokens[run_id]


__all__ = ["DEFAULT_CANCEL_REASON", "ExecutionService"]
