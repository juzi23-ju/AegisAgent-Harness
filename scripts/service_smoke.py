#!/usr/bin/env python3
"""End-to-end smoke test for the AegisAgent Harness HTTP execution service.

Default mode starts a temporary server subprocess with a random bearer token,
submits one run with ``POST /runs``, streams ``GET /runs/{id}/events`` over SSE,
prints every event type with a data summary (truncated to 500 characters), and
prints the terminal result.  Exit code is 0 only when the run succeeds.

``--serve --port N`` is the internal server mode used by the parent process.
Token and credentials are never printed or written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROMPT = "计算17+25，只回复结果数字"
MODEL = "deepseek-v4.1-flash-1214"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TOKEN_SUBJECT = "smoke"
TERMINAL_EVENTS = frozenset(
    {"run.succeeded", "run.failed", "run.cancelled", "run.unknown"}
)
DATA_SUMMARY_LIMIT = 500
READY_TIMEOUT = 30.0
TOTAL_TIMEOUT = 120.0


def _ensure_repo_root_on_path() -> None:
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def _build_opener() -> urllib.request.OpenerDirector:
    # Bypass environment HTTP proxies for the loopback server.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _summary(text: str, limit: int = DATA_SUMMARY_LIMIT) -> str:
    one_line = " ".join(text.splitlines())
    if len(one_line) <= limit:
        return one_line
    return one_line[:limit] + "…"


def _format_result(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _wait_for_ready(opener, port: int, timeout: float, proc) -> bool:
    url = f"http://127.0.0.1:{port}/runs/nonexistent"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(
                f"error: server process exited early (code {proc.returncode})",
                file=sys.stderr,
                flush=True,
            )
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        request = urllib.request.Request(url, method="GET")
        try:
            with opener.open(request, timeout=min(2.0, max(0.1, remaining))) as resp:
                resp.read(128)
            # Any HTTP response means the server is listening and serving.
            return True
        except urllib.error.HTTPError as exc:
            code = exc.code
            try:
                exc.close()
            except Exception:
                pass
            # The liveness probe expects 401 for an unauthenticated /runs/* request.
            if code == 401:
                return True
            return True
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(0.2)
    return False


def _submit_run(opener, port: int, token: str, timeout: float) -> str | None:
    url = f"http://127.0.0.1:{port}/runs"
    body = json.dumps({"input": PROMPT}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with opener.open(request, timeout=max(0.1, timeout)) as resp:
            status = resp.status
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        print(
            f"error: POST /runs failed with HTTP {exc.code}: {_summary(detail)}",
            file=sys.stderr,
            flush=True,
        )
        return None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        print(f"error: POST /runs failed: {exc}", file=sys.stderr, flush=True)
        return None
    if status != 202:
        print(
            f"error: POST /runs returned unexpected HTTP {status}",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        print(
            f"error: POST /runs returned invalid JSON: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    run_id = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(run_id, str) or not run_id:
        print("error: POST /runs response missing id", file=sys.stderr, flush=True)
        return None
    return run_id


def _stream_events(
    port: int, token: str, run_id: str, out: queue.Queue, timeout: float
) -> None:
    quoted_id = urllib.parse.quote(run_id, safe="")
    url = f"http://127.0.0.1:{port}/runs/{quoted_id}/events"
    request = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        },
    )
    opener = _build_opener()
    try:
        with opener.open(request, timeout=max(0.1, timeout)) as resp:
            if resp.status != 200:
                out.put(("error", f"SSE returned unexpected HTTP {resp.status}"))
                return
            event_name: str | None = None
            data_parts: list[str] = []

            def flush() -> None:
                nonlocal event_name, data_parts
                if data_parts:
                    out.put(
                        ("event", event_name or "message", "\n".join(data_parts))
                    )
                event_name = None
                data_parts = []

            for raw in resp:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    flush()
                    continue
                if line.startswith(":"):
                    continue
                field, sep, value = line.partition(":")
                if not sep:
                    continue
                if value.startswith(" "):
                    value = value[1:]
                if field == "event":
                    event_name = value
                elif field == "data":
                    data_parts.append(value)
                # id/retry lines are ignored.
            flush()
        out.put(("eof",))
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        out.put(("error", f"SSE failed with HTTP {exc.code}: {_summary(detail)}"))
    except Exception as exc:  # reported to the main thread
        out.put(("error", f"SSE read failed: {type(exc).__name__}: {exc}"))


def _emit_terminal(event_type: str, parsed, raw: str) -> bool:
    result = None
    error = None
    if isinstance(parsed, dict):
        result = parsed.get("result")
        error = parsed.get("error")
        payload = parsed.get("payload")
        if isinstance(payload, dict):
            if result is None:
                result = payload.get("result")
            if error is None:
                error = payload.get("error")
    print(f"terminal: {event_type}", flush=True)
    if error is not None:
        print(f"error: {_summary(_format_result(error), 2000)}", flush=True)
    if result is not None:
        print(f"result: {_format_result(result)}", flush=True)
    elif event_type == "run.succeeded":
        print("result: null", flush=True)
    return event_type == "run.succeeded"


def _consume_events(port: int, token: str, run_id: str, deadline: float) -> int:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        print(
            "error: total timeout exceeded before streaming events",
            file=sys.stderr,
            flush=True,
        )
        return 1
    messages: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=_stream_events,
        args=(port, token, run_id, messages, max(0.1, remaining)),
        name="aegis-agent-sse",
        daemon=True,
    )
    worker.start()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("error: total timeout exceeded", file=sys.stderr, flush=True)
            return 1
        try:
            message = messages.get(timeout=remaining)
        except queue.Empty:
            print("error: total timeout exceeded", file=sys.stderr, flush=True)
            return 1
        kind = message[0]
        if kind == "eof":
            print(
                "error: SSE stream ended before a terminal event",
                file=sys.stderr,
                flush=True,
            )
            return 1
        if kind == "error":
            print(f"error: {message[1]}", file=sys.stderr, flush=True)
            return 1
        event_type, raw_data = message[1], message[2]
        parsed = None
        if raw_data:
            try:
                parsed = json.loads(raw_data)
            except ValueError:
                parsed = None
        if (not event_type or event_type == "message") and isinstance(parsed, dict):
            data_type = parsed.get("type")
            if isinstance(data_type, str) and data_type:
                event_type = data_type
        print(f"event: {event_type} | data: {_summary(raw_data)}", flush=True)
        if event_type in TERMINAL_EVENTS:
            ok = _emit_terminal(event_type, parsed, raw_data)
            return 0 if ok else 1


def _stop_process(proc) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def run_default(args: argparse.Namespace) -> int:
    if not os.environ.get("BAILIAN_API_KEY"):
        print(
            "error: BAILIAN_API_KEY is not set; cannot run the smoke test",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if args.port is not None:
        if not (1 <= args.port <= 65535):
            print(
                "error: --port must be between 1 and 65535",
                file=sys.stderr,
                flush=True,
            )
            return 2
        port = args.port
    else:
        port = _pick_port()
    token = secrets.token_urlsafe(32)
    env = os.environ.copy()
    env["AEGIS_SERVICE_TOKENS"] = f"{TOKEN_SUBJECT}:{token}"
    script = str(Path(__file__).resolve())
    cmd = [sys.executable, script, "--serve", "--port", str(port)]
    deadline = time.monotonic() + TOTAL_TIMEOUT
    proc = subprocess.Popen(cmd, env=env)
    try:
        opener = _build_opener()
        ready_timeout = min(READY_TIMEOUT, max(0.0, deadline - time.monotonic()))
        if ready_timeout <= 0 or not _wait_for_ready(
            opener, port, ready_timeout, proc
        ):
            if deadline - time.monotonic() <= 0:
                print(
                    "error: total timeout exceeded while waiting for server",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    "error: service did not become ready within 30s",
                    file=sys.stderr,
                    flush=True,
                )
            return 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                "error: total timeout exceeded before submitting run",
                file=sys.stderr,
                flush=True,
            )
            return 1
        run_id = _submit_run(opener, port, token, remaining)
        if run_id is None:
            return 1
        print(f"run: {run_id}", flush=True)
        return _consume_events(port, token, run_id, deadline)
    finally:
        _stop_process(proc)


def run_serve(args: argparse.Namespace) -> int:
    if args.port is None or not (1 <= args.port <= 65535):
        print(
            "error: --serve requires --port between 1 and 65535",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if not os.environ.get("BAILIAN_API_KEY"):
        print(
            "error: BAILIAN_API_KEY is not set; cannot start the service",
            file=sys.stderr,
            flush=True,
        )
        return 2
    _ensure_repo_root_on_path()
    import uvicorn
    from aegis_agent.service import create_app

    def agent_factory():
        from aegis_agent.core import AegisAgent

        return AegisAgent(
            model=MODEL,
            api_key=os.environ["BAILIAN_API_KEY"],
            base_url=BASE_URL,
        )

    fd, db_path = tempfile.mkstemp(prefix="aegis-agent-smoke-", suffix=".db")
    os.close(fd)
    try:
        app = create_app(db_path=db_path, agent_factory=agent_factory)
        uvicorn.run(app, host="127.0.0.1", port=args.port)
    finally:
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(db_path + suffix)
            except OSError:
                pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smoke-test the AegisAgent Harness HTTP execution service end to end.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="run the temporary AegisAgent Harness service (internal, used by the parent)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port for --serve (default: pick a free port)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve:
        return run_serve(args)
    return run_default(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr, flush=True)
        sys.exit(130)