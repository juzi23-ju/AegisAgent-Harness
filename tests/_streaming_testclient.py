"""Streaming-capable TestClient compatible with locked Starlette releases.

Starlette's ``TestClient`` in some releases (for example the version pinned in
``poetry.lock`` for CI) buffers the entire ASGI response body in memory before
returning from ``handle_request``.  In that implementation ``client.stream()``
cannot observe SSE frames incrementally: the call blocks until the ASGI app
finishes (for example until an approval timeout or a gated runner timeout),
which breaks tests that need to react to ``run.waiting_approval`` or to
mid-stream disconnect/resume.

Newer Starlette releases stream the response through a memory object stream.
``StreamingTestClient`` installs that streaming transport for its own requests
only, temporarily substituting ``starlette.testclient._TestClientTransport``
while the installed ``TestClient`` initializes, and reuses the stock
``TestClient`` lifespan/portal machinery unchanged.  Streaming, auth and SSE
behaviour therefore match production ASGI semantics on both old and new
Starlette versions.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from concurrent.futures import Future, wait as wait_futures
from typing import Any

import anyio
import starlette.testclient as _starlette_testclient

httpx = _starlette_testclient.httpx


class _TestClientResponseStream(httpx.SyncByteStream):
    def __init__(
            self,
            body: Generator[bytes, None, None],
            exit_stack: contextlib.ExitStack,
    ) -> None:
        self._body = body
        self._exit_stack = exit_stack

    def __iter__(self) -> Generator[bytes, None, None]:
        return self._body

    def close(self) -> None:
        self._exit_stack.close()


class _StreamingTransport(httpx.BaseTransport):
    """Synchronous TestClient transport that streams response bodies."""

    def __init__(
            self,
            app: Any,
            portal_factory: Callable[[], contextlib.AbstractContextManager[Any]],
            raise_server_exceptions: bool = True,
            root_path: str = "",
            *,
            client: tuple[str, int],
            app_state: dict[str, Any],
    ) -> None:
        self.app = app
        self.raise_server_exceptions = raise_server_exceptions
        self.root_path = root_path
        self.portal_factory = portal_factory
        self.app_state = app_state
        self.client = client
        self._open_requests: set[Callable[[], None]] = set()

    def close(self) -> None:
        with contextlib.ExitStack() as stack:
            while self._open_requests:
                stack.callback(self._open_requests.pop())

    def handle_request(self, request: Any) -> Any:
        scheme = request.url.scheme
        host = request.url.raw_host.decode(encoding="ascii")
        path = request.url.path
        raw_path = request.url.raw_path
        query = request.url.query.decode(encoding="ascii")

        default_port = {"http": 80, "https": 443, "ws": 80, "wss": 443}[scheme]
        port = request.url.port
        if port is None:
            port = default_port

        if "host" in request.headers:
            headers: list[tuple[bytes, bytes]] = []
        else:  # pragma: no cover
            headers = [(b"host", request.url.netloc)]
        headers += [
            (key.lower().encode(), value.encode())
            for key, value in request.headers.multi_items()
        ]

        scope: dict[str, Any] = {
            "type": "http",
            "http_version": "1.1",
            "method": request.method,
            "path": path,
            "raw_path": raw_path.split(b"?", 1)[0],
            "root_path": self.root_path,
            "scheme": scheme,
            "query_string": query.encode("ascii"),
            "headers": headers,
            "client": self.client,
            "server": [host, port],
            "extensions": {
                "http.response.debug": {},
                "http.response.trailers": {},
            },
            "state": self.app_state.copy(),
        }

        request_complete = False
        response_started = False
        body_complete = False
        trailers_expected = False
        trailers: list[tuple[bytes, bytes]] = []
        response_complete: anyio.Event
        raw_kwargs: dict[str, Any] = {}

        async def receive() -> dict[str, Any]:
            nonlocal request_complete

            if request_complete:
                if not response_complete.is_set():
                    await response_complete.wait()
                return {"type": "http.disconnect"}

            body = request.read()
            if isinstance(body, str):
                body_bytes: bytes = body.encode("utf-8")  # pragma: no cover
            elif body is None:
                body_bytes: bytes = b""  # pragma: no cover
            else:  # pragma: no cover
                body_bytes = body

            request_complete = True
            return {"type": "http.request", "body": body_bytes}

        async def send(message: dict[str, Any]) -> None:
            nonlocal raw_kwargs, response_started, body_complete
            nonlocal trailers_expected, trailers

            if message["type"] == "http.response.start":
                assert not response_started, (
                    'Received multiple "http.response.start" messages.'
                )
                raw_kwargs["status_code"] = message["status"]
                raw_kwargs["headers"] = [
                    (key.decode(), value.decode())
                    for key, value in message.get("headers", [])
                ]
                response_started = True
                trailers_expected = message.get("trailers", False)
                response_available.set()
            elif message["type"] == "http.response.body":
                assert response_started, (
                    'Received "http.response.body" without '
                    '"http.response.start".'
                )
                assert not response_complete.is_set(), (
                    'Received "http.response.body" after response completed.'
                )
                assert not body_complete, (
                    'Received "http.response.body" after body completed.'
                )
                body = message.get("body", b"")
                more_body = message.get("more_body", False)
                await body_tx.send(
                    (bytes(body), not more_body and not trailers_expected)
                )
                if not more_body:
                    body_complete = True
            elif message["type"] == "http.response.trailers":
                assert trailers_expected, (
                    'Received "http.response.trailers" without declaring trailers.'
                )
                assert body_complete, (
                    'Received "http.response.trailers" before body completed.'
                )
                assert not response_complete.is_set(), (
                    'Received "http.response.trailers" after response completed.'
                )
                trailers.extend(message.get("headers", []))
                if not message.get("more_trailers", False):
                    response_complete.set()

        async def run_app(*, task_status: Any = anyio.TASK_STATUS_IGNORED) -> None:
            try:
                with anyio.CancelScope() as run_scope:
                    task_status.started(run_scope)
                    async with body_tx:
                        await self.app(scope, receive, send)
            finally:
                response_available.set()

        async def receive_body() -> bytes:
            body, complete = await body_rx.receive()
            if complete:
                response_complete.set()
            return body

        def iter_body() -> Generator[bytes, None, None]:
            while True:
                try:
                    body = portal.call(receive_body)
                except anyio.EndOfStream:
                    break
                if request.method != "HEAD" and body:
                    yield body
            exit_stack.close()

        def cancel_if_incomplete() -> None:
            if not response_complete.is_set():
                cancel_scope.cancel()

        def close_app(
                exc_type: type[BaseException] | None,
                *_: Any,
        ) -> None:
            if app_task is None:  # pragma: no cover
                portal.call(cancel_scope.cancel)
                return
            if not app_task.done():
                portal.call(cancel_if_incomplete)
            wait_futures([app_task])
            self._open_requests.discard(abort)
            if (
                    exc_type is None
                    and self.raise_server_exceptions
                    and (exception := app_task.exception())
            ):
                raise exception

        def abort() -> None:
            portal.call(cancel_scope.cancel)
            exit_stack.close()

        app_task: Future[None] | None = None
        cancel_scope: Any = None
        with contextlib.ExitStack() as stack:
            portal = stack.enter_context(self.portal_factory())
            response_available = portal.call(anyio.Event)
            response_complete = portal.call(anyio.Event)
            body_tx, body_rx = portal.call(
                anyio.create_memory_object_stream[tuple[bytes, bool]], 0
            )
            stack.callback(body_tx.close)
            stack.callback(body_rx.close)
            stack.push(close_app)
            app_task, cancel_scope = portal.start_task(run_app)
            portal.call(response_available.wait)

            if not response_started:
                stack.close()
                if self.raise_server_exceptions:
                    raise AssertionError("TestClient did not receive any response.")
                raw_kwargs = {
                    "status_code": 500,
                    "headers": [],
                    "stream": httpx.ByteStream(b""),
                }
            else:
                exit_stack = stack.pop_all()
                self._open_requests.add(abort)
                raw_kwargs["stream"] = _TestClientResponseStream(
                    iter_body(), exit_stack
                )

        response = httpx.Response(**raw_kwargs, request=request)
        if trailers_expected:
            response.extensions["http.response.trailers"] = trailers
        return response


class StreamingTestClient(_starlette_testclient.TestClient):
    """TestClient that always streams response bodies incrementally."""

    def __init__(self, app: Any, *args: Any, **kwargs: Any) -> None:
        original = getattr(_starlette_testclient, "_TestClientTransport", None)
        had_original = hasattr(_starlette_testclient, "_TestClientTransport")
        _starlette_testclient._TestClientTransport = _StreamingTransport
        try:
            super().__init__(app, *args, **kwargs)
        finally:
            if had_original:
                _starlette_testclient._TestClientTransport = original
            else:  # pragma: no cover
                delattr(_starlette_testclient, "_TestClientTransport")


__all__ = ["StreamingTestClient"]
