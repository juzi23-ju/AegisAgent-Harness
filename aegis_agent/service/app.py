"""FastAPI app factory for the AegisAgent execution service (optional extra)."""

from __future__ import annotations

import asyncio
import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

try:
    from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field
    from starlette.background import BackgroundTask
except ImportError as exc:  # pragma: no cover - exercised when extra is absent
    raise ImportError(
        "FastAPI is required for aegis_agent.service.app; install the optional "
        "dependency with `pip install 'aegis-agent-harness[api]'` (or `uv pip install fastapi`)."
    ) from exc

from ..env import get_env
from .execution import ExecutionService
from .models import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    EventCursorError,
    IdempotencyConflictError,
    RunEvent,
    RunLimitExceededError,
    RunStatus,
    TERMINAL_STATUSES,
    json_dumps,
    normalize_approval_decision,
)
from .store import SQLiteRunStore


DEV_AUTH_MODE = "dev"
TOKEN_AUTH_MODE = "token"
DEV_SUBJECT = "local-dev"
DEFAULT_MAX_ACTIVE_RUNS = 4
DEFAULT_MAX_QUEUED_RUNS = 16
DEFAULT_MAX_SSE_CONNECTIONS = 32
DEFAULT_MAX_REQUEST_BYTES = 1_048_576
IDEMPOTENCY_KEY_MAX_LENGTH = 256
APPROVAL_FIELD_MAX_LENGTH = 512
REQUEST_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


async def _send_request_too_large(send: Callable[[dict[str, Any]], Any]) -> None:
    body = json_dumps({"detail": "request body too large"}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": 413,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    })
    await send({"type": "http.response.body", "body": body})


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing a maximum HTTP request body size.

    The limit is checked against the declared ``Content-Length`` first and
    then enforced while accumulating actual ``receive()`` bytes, so chunked
    requests and lying ``Content-Length`` headers are also rejected.  Non-HTTP
    scopes (websocket/lifespan) and bodyless methods (GET/HEAD/OPTIONS, which
    includes SSE GET streaming) pass through untouched.  When a request is
    rejected the downstream app is never called, so no run record is created.
    """

    def __init__(self, app: Any, max_body_bytes: int = DEFAULT_MAX_REQUEST_BYTES):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if (
                scope.get("type") != "http"
                or scope.get("method", "").upper() not in REQUEST_BODY_METHODS
        ):
            await self.app(scope, receive, send)
            return
        limit = self.max_body_bytes
        for raw_name, raw_value in scope.get("headers") or ():
            if raw_name.lower() == b"content-length":
                try:
                    declared = int(raw_value.decode("latin-1").strip())
                except (UnicodeDecodeError, ValueError):
                    break
                if declared > limit:
                    await _send_request_too_large(send)
                    return
                break
        body = bytearray()
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            if message.get("type") != "http.request":
                continue
            body.extend(message.get("body", b"") or b"")
            if len(body) > limit:
                await _send_request_too_large(send)
                return
            if not message.get("more_body", False):
                break
        body_bytes = bytes(body)
        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": body_bytes,
                    "more_body": False,
                }
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


def _parse_service_tokens() -> list[tuple[str, str]]:
    """Parse configured ``(subject, token)`` pairs from the environment.

    Malformed non-empty ``AEGIS_SERVICE_TOKENS`` entries raise
    ``RuntimeError`` (fail closed) without echoing token values. Empty entries
    produced by comma separators are ignored, and a blank/whitespace-only whole
    value is treated as unset.
    """

    tokens: list[tuple[str, str]] = []
    raw_multi = get_env("AEGIS_SERVICE_TOKENS", "")
    if raw_multi.strip():
        for index, entry in enumerate(raw_multi.split(","), start=1):
            entry = entry.strip()
            if not entry:
                continue
            if ":" not in entry:
                raise RuntimeError(
                    "AEGIS_SERVICE_TOKENS contains a malformed entry "
                    f"(entry {index}): expected 'subject:token'"
                )
            subject, token = entry.split(":", 1)
            subject = subject.strip()
            token = token.strip()
            if not subject or not token:
                raise RuntimeError(
                    "AEGIS_SERVICE_TOKENS contains a malformed entry "
                    f"(entry {index}): subject and token must both be non-empty"
                )
            tokens.append((subject, token))
    single = get_env("AEGIS_SERVICE_TOKEN", "").strip()
    if single:
        subject = get_env("AEGIS_SERVICE_SUBJECT", "default").strip()
        tokens.append((subject or "default", single))
    return tokens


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


class RunCreateRequest(BaseModel):
    """Body for ``POST /runs``."""

    input: Any = Field(..., description="Run input passed to the injected runner")
    idempotency_key: str | None = Field(
        default=None,
        max_length=IDEMPOTENCY_KEY_MAX_LENGTH,
        description="Optional idempotency key; the Idempotency-Key header takes precedence",
    )


class ApprovalDecisionRequest(BaseModel):
    """Body for ``POST /runs/{id}/approvals/{aid}``."""

    decision: str = Field(
        ...,
        description="'approve' or 'reject' ('approved'/'rejected' are accepted aliases)",
    )
    reason: str | None = Field(
        default=None,
        max_length=APPROVAL_FIELD_MAX_LENGTH,
        description="Optional decision reason",
    )
    actor: str | None = Field(
        default=None,
        max_length=APPROVAL_FIELD_MAX_LENGTH,
        description="Ignored for identity; recorded as claimed_actor",
    )


def _parse_event_cursor(after: str | None, last_event_id: str | None) -> int:
    """Resolve the resume cursor; explicit ``after`` wins over the header."""

    raw: Any = after if after is not None else last_event_id
    if raw is None:
        return 0
    if isinstance(raw, str):
        raw = raw.strip()
    if raw == "":
        raise EventCursorError("event cursor is unavailable")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise EventCursorError("event cursor is invalid or unavailable") from exc
    if value < 0:
        raise EventCursorError("event cursor is invalid or unavailable")
    return value


def _format_sse_event(event: RunEvent) -> str:
    data = json_dumps(event.to_sse_data())
    return f"id: {event.seq}\nevent: {event.type}\ndata: {data}\n\n"


def create_app(
        store: SQLiteRunStore | ExecutionService | str | Path | None = None,
        runner: Any = None,
        *,
        service: ExecutionService | None = None,
        db_path: str | Path | None = None,
        agent_factory: Callable[[], Any] | None = None,
        max_workers: int = 1,
        start: bool = True,
        cancel_wait: float = 1.0,
        heartbeat_interval: float = 15.0,
        poll_interval: float = 1.0,
        sse_batch_size: int = 100,
        sse_shared_reads: bool = True,
        approval_service: Any | None = None,
        event_buffer_size: int = 1000,
        instance_id: str | None = None,
        heartbeat_ttl: float | None = None,
        max_active_runs: int | None = None,
        max_queued_runs: int | None = None,
        run_heartbeat_interval: float | None = None,
        reconcile_interval: float | None = None,
        approval_timeout: float | None = None,
        approval_poll_interval: float = 0.02,
        console_runtime: bool = False,
) -> FastAPI:
    """Build a FastAPI application bound to an :class:`ExecutionService`.

    Typical uses::

        create_app(db_path, runner=fake_runner)
        create_app(store, runner=fake_runner)
        create_app(service=existing_service)

    The first positional argument may be a SQLite path, a ``SQLiteRunStore``
    or an ``ExecutionService``.  With no store/db_path an in-memory SQLite
    database is used.  The service is started immediately and closed by the
    app lifespan on shutdown.
    """

    heartbeat_interval = float(heartbeat_interval)
    poll_interval = float(poll_interval)
    if heartbeat_interval <= 0:
        raise ValueError("heartbeat_interval must be positive")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    if (
            isinstance(sse_batch_size, bool)
            or not isinstance(sse_batch_size, int)
            or sse_batch_size < 1
    ):
        raise ValueError("sse_batch_size must be a positive integer")

    tokens = _parse_service_tokens()
    require_auth = get_env("AEGIS_REQUIRE_AUTH", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if require_auth and not tokens:
        raise RuntimeError(
            "AEGIS_REQUIRE_AUTH is enabled but no service token is configured; "
            "set AEGIS_SERVICE_TOKEN or AEGIS_SERVICE_TOKENS"
        )
    auth_mode = TOKEN_AUTH_MODE if tokens else DEV_AUTH_MODE
    if max_active_runs is None:
        max_active_runs = _read_limit_env(
            "AEGIS_MAX_ACTIVE_RUNS", DEFAULT_MAX_ACTIVE_RUNS
        )
    elif (
            isinstance(max_active_runs, bool)
            or not isinstance(max_active_runs, int)
            or max_active_runs < 0
    ):
        raise ValueError("max_active_runs must be a non-negative integer")
    if max_queued_runs is None:
        max_queued_runs = _read_limit_env(
            "AEGIS_MAX_QUEUED_RUNS", DEFAULT_MAX_QUEUED_RUNS
        )
    elif (
            isinstance(max_queued_runs, bool)
            or not isinstance(max_queued_runs, int)
            or max_queued_runs < 0
    ):
        raise ValueError("max_queued_runs must be a non-negative integer")
    max_sse_connections = _read_limit_env(
        "AEGIS_MAX_SSE_CONNECTIONS", DEFAULT_MAX_SSE_CONNECTIONS
    )
    max_request_bytes = _read_limit_env(
        "AEGIS_MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES
    )

    def _authenticate(authorization: str | None) -> str | None:
        if authorization is None:
            return None
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        candidate = parts[1].strip()
        if not candidate:
            return None
        candidate_bytes = candidate.encode("utf-8")
        for subject, configured in tokens:
            if hmac.compare_digest(candidate_bytes, configured.encode("utf-8")):
                return subject
        return None

    if service is not None:
        if store is not None or runner is not None or db_path is not None:
            raise ValueError("pass either service or store/runner/db_path, not both")
        execution = service
    elif isinstance(store, ExecutionService):
        if runner is not None or agent_factory is not None or db_path is not None:
            raise ValueError(
                "runner/agent_factory/db_path cannot be combined with an ExecutionService store"
            )
        execution = store
    else:
        if db_path is not None:
            if store is not None:
                raise ValueError("pass either store or db_path, not both")
            store = db_path
        execution = ExecutionService(
            store,
            runner,
            agent_factory=agent_factory,
            max_workers=max_workers,
            start=start and not console_runtime,
            cancel_wait=cancel_wait,
            approval_service=approval_service,
            event_buffer_size=event_buffer_size,
            instance_id=instance_id,
            heartbeat_ttl=heartbeat_ttl,
            max_active_runs=max_active_runs,
            max_queued_runs=max_queued_runs,
            run_heartbeat_interval=run_heartbeat_interval,
            reconcile_interval=reconcile_interval,
            approval_timeout=approval_timeout,
            approval_poll_interval=approval_poll_interval,
        )

    from .console import ConsoleRegistry, ConsoleRuntime, install_console_api
    registry = ConsoleRegistry(execution.store) if isinstance(getattr(execution, "store", None), SQLiteRunStore) else None
    if console_runtime:
        if registry is None:
            raise ValueError("console runtime requires a SQLiteRunStore")
        execution.runner = ConsoleRuntime(execution, registry, execution.runner)
        if start:
            execution.start()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            if sse_reader is not None:
                await sse_reader.close()
            execution.close()

    app = FastAPI(
        title="AegisAgent Execution Service",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.service = execution
    from .event_reader import SSEReadCoordinator
    sse_reader = SSEReadCoordinator() if sse_shared_reads else None
    app.state.sse_read_coordinator = sse_reader
    app.state.auth_mode = auth_mode
    sse_lock = threading.Lock()
    sse_connections = 0

    def _current_subject(request: Request) -> str:
        return getattr(request.state, "auth_subject", DEV_SUBJECT)

    def _visible_run(run_id: str, subject: str) -> Any:
        record = execution.get(run_id)
        if record is None:
            return None
        if auth_mode == TOKEN_AUTH_MODE and record.owner != subject:
            return None
        return record

    @app.middleware("http")
    async def auth_and_mode_middleware(request: Request, call_next):
        path = request.url.path
        requires_auth = path == "/runs" or path.startswith("/runs/") or path == "/platform" or path.startswith("/platform/")
        subject = DEV_SUBJECT
        if auth_mode == TOKEN_AUTH_MODE and requires_auth:
            matched = _authenticate(request.headers.get("authorization"))
            if matched is None:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "authentication required"},
                    headers={"X-Auth-Mode": auth_mode},
                )
            subject = matched
        request.state.auth_subject = subject
        response = await call_next(request)
        response.headers["X-Auth-Mode"] = auth_mode
        return response

    # Registered after the auth middleware so it is the outermost layer:
    # oversized bodies are rejected before routing or run creation.
    app.add_middleware(
        RequestSizeLimitMiddleware, max_body_bytes=max_request_bytes
    )

    @app.get("/", include_in_schema=False)
    def console_index():
        return FileResponse(Path(__file__).parent / "web" / "index.html", headers={
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        })

    @app.get("/console/{asset}", include_in_schema=False)
    def console_asset(asset: str):
        if asset not in {"style.css", "app.js", "platform.js", "platform.css"}:
            raise HTTPException(status_code=404, detail="asset not found")
        return FileResponse(Path(__file__).parent / "web" / asset,
                            headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})

    @app.get("/runs")
    def list_runs(request: Request, limit: int = Query(default=100, ge=1, le=200),
                  offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
        owner = _current_subject(request) if auth_mode == TOKEN_AUTH_MODE else None
        records = execution.store.list_recent_runs(owner=owner, limit=limit, offset=offset)
        return {"runs": [record.to_dict() for record in records],
                "limit": limit, "offset": offset}

    @app.get("/runs/{run_id}/approvals")
    def list_approvals(run_id: str, request: Request) -> dict[str, Any]:
        if _visible_run(run_id, _current_subject(request)) is None:
            raise HTTPException(status_code=404, detail="run not found")
        return {"approvals": [a.to_dict() for a in execution.store.list_approvals(run_id)]}

    @app.post("/runs", status_code=202)
    def create_run(
            payload: RunCreateRequest,
            response: Response,
            request: Request,
            idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        if (
                idempotency_key is not None
                and len(idempotency_key) > IDEMPOTENCY_KEY_MAX_LENGTH
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Idempotency-Key header must be at most "
                    f"{IDEMPOTENCY_KEY_MAX_LENGTH} characters"
                ),
            )
        if console_runtime and not (
                isinstance(payload.input, dict)
                and isinstance(payload.input.get("console"), dict)
        ):
            raise HTTPException(
                status_code=409,
                detail="控制台模式请通过控制台执行任务：请先在「模型连接」添加模型并绑定 Agent",
            )
        subject = _current_subject(request)
        key: str | None = None
        if idempotency_key is not None:
            key = idempotency_key.strip() or None
        if key is None and payload.idempotency_key is not None:
            body_key = payload.idempotency_key.strip()
            key = body_key or None
        try:
            record = execution.submit(payload.input, idempotency_key=key, owner=subject)
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RunLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503, detail="execution service unavailable"
            ) from exc
        if auth_mode == TOKEN_AUTH_MODE and record.owner != subject:
            raise HTTPException(status_code=404, detail="run not found")
        response.headers["Location"] = f"/runs/{record.id}"
        return record.to_dict()

    @app.get("/runs/{run_id}")
    def get_run(run_id: str, request: Request) -> dict[str, Any]:
        record = _visible_run(run_id, _current_subject(request))
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        return record.to_dict()

    @app.post("/runs/{run_id}/cancel")
    def cancel_run(run_id: str, request: Request) -> dict[str, Any]:
        if _visible_run(run_id, _current_subject(request)) is None:
            raise HTTPException(status_code=404, detail="run not found")
        record = execution.cancel(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        return record.to_dict()

    @app.get("/runs/{run_id}/events")
    async def stream_run_events(
            run_id: str,
            request: Request,
            after: str | None = None,
            last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        nonlocal sse_connections
        subject = _current_subject(request)
        if await asyncio.to_thread(_visible_run, run_id, subject) is None:
            raise HTTPException(status_code=404, detail="run not found")
        try:
            cursor = _parse_event_cursor(after, last_event_id)
            await asyncio.to_thread(execution.validate_event_cursor, run_id, cursor)
        except EventCursorError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        with sse_lock:
            if sse_connections >= max_sse_connections:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "SSE connection limit exceeded: "
                        f"connections={sse_connections}, "
                        f"limit={max_sse_connections} "
                        "(AEGIS_MAX_SSE_CONNECTIONS)"
                    ),
                )
            sse_connections += 1
        released = False

        def release() -> None:
            nonlocal released, sse_connections
            with sse_lock:
                if not released:
                    released = True
                    sse_connections -= 1

        async def event_stream():
            nonlocal cursor
            try:
                last_sent = time.monotonic()
                while True:
                    notifier_store = getattr(execution, 'store', None)
                    ticket = notifier_store.event_ticket(run_id) if hasattr(notifier_store, 'event_ticket') else None
                    try:
                        async def fetch_events():
                            return await asyncio.to_thread(execution.list_events, run_id,
                                after=cursor, limit=sse_batch_size)
                        if sse_reader is not None and ticket is not None:
                            events = await sse_reader.read(('events', run_id, cursor, sse_batch_size, ticket), fetch_events)
                        else:
                            events = await fetch_events()
                    except RuntimeError:
                        return
                    if events:
                        if events[0].seq > cursor + 1:
                            # The bounded retention window moved past this cursor
                            # mid-stream.  End instead of silently skipping; a
                            # reconnect with the old cursor receives 410.
                            return
                        for event in events:
                            yield _format_sse_event(event)
                            cursor = event.seq
                            last_sent = time.monotonic()
                            if event.is_terminal:
                                return
                        continue
                    async def fetch_run():
                        return await asyncio.to_thread(execution.get, run_id)
                    if sse_reader is not None and ticket is not None:
                        current = await sse_reader.read(('run', run_id, ticket), fetch_run)
                    else:
                        current = await fetch_run()
                    if current is None:
                        return
                    if current.status in TERMINAL_STATUSES:
                        # The terminal status update and its event are committed
                        # atomically in one transaction.  Seeing a terminal status
                        # right after an empty list_events() means the terminal
                        # event committed in between; re-check the event log once
                        # so the terminal event is never dropped.
                        try:
                            pending = await asyncio.to_thread(
                                execution.list_events,
                                run_id,
                                after=cursor,
                                limit=sse_batch_size,
                            )
                        except RuntimeError:
                            return
                        if not pending:
                            return
                        # Consume the forced durable recheck directly. Re-entering
                        # the shared cache here could reuse the earlier empty
                        # snapshot when a notification was lost or unchanged.
                        if pending[0].seq > cursor + 1:
                            return
                        for event in pending:
                            yield _format_sse_event(event)
                            cursor = event.seq
                            last_sent = time.monotonic()
                            if event.is_terminal:
                                return
                        continue
                    now = time.monotonic()
                    elapsed = now - last_sent
                    if elapsed >= heartbeat_interval:
                        # SSE comment heartbeat: no id/event/data, so it never
                        # advances or occupies the seq cursor.
                        yield ": heartbeat\n\n"
                        last_sent = time.monotonic()
                        continue
                    delay = min(poll_interval, max(0.0, heartbeat_interval - elapsed))
                    if ticket is not None:
                        await notifier_store.wait_for_events(run_id, ticket, timeout=delay)
                    else:
                        await asyncio.sleep(delay)
            finally:
                release()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
            background=BackgroundTask(release),
        )

    @app.post("/runs/{run_id}/approvals/{approval_id}")
    def decide_approval(
            run_id: str,
            approval_id: str,
            payload: ApprovalDecisionRequest,
            request: Request,
    ) -> dict[str, Any]:
        subject = _current_subject(request)
        if _visible_run(run_id, subject) is None:
            raise HTTPException(status_code=404, detail="run not found")
        try:
            decision = normalize_approval_decision(payload.decision)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            record, _created = execution.decide_approval(
                run_id,
                approval_id,
                decision,
                reason=payload.reason,
                actor=subject,
                claimed_actor=payload.actor,
            )
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail="approval not found") from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if record.result is not None:
            return record.result
        return record.to_dict()

    if registry is not None:
        install_console_api(app, execution, registry, console_runtime, _current_subject, auth_mode)
    return app


__all__ = ["ApprovalDecisionRequest", "RunCreateRequest", "create_app"]
