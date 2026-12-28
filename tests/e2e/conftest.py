"""Fixtures for real-browser E2E tests of the AegisAgent console.

Each test gets an isolated temporary SQLite database served by its own uvicorn
subprocess on a free loopback port, plus a local loopback fake OpenAI-compatible
model server.  No persistent 8010 service, real API key, or external network is
used.  Failure screenshots are written to ``tests/e2e/artifacts/``.

By default the browser is the system Microsoft Edge
(``chromium.launch(channel="msedge", headless=True)``) and no browser is
downloaded.  Set ``AEGIS_E2E_CHANNEL=chromium`` to use Playwright's bundled
Chromium instead (CI runners install that Chromium explicitly).
"""

from __future__ import annotations

import json
import os
import tempfile as _tempfile
# Some Windows hosts have a broken ACL on the system Temp dir, which makes
# Playwright fail at mkdtemp. Fall back to a project-local temp dir.
try:
    _probe = _tempfile.mkdtemp(prefix='aegis-e2e-probe-')
    os.rmdir(_probe)
except OSError:
    _local_tmp = os.path.join(os.path.dirname(__file__), 'artifacts', '.tmp')
    os.makedirs(_local_tmp, exist_ok=True)
    os.environ['TEMP'] = _local_tmp
    os.environ['TMP'] = _local_tmp

import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover - exercised when the e2e extra is absent
    sync_playwright = None

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

MODEL_NAME = "fake-e2e-model"
MODEL_REPLY = "E2E-FAKE-REPLY-85"
MODEL_USAGE = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}


class FakeOpenAIServer:
    """Threaded local HTTP server implementing /v1/models and /v1/chat/completions."""

    def __init__(self, model_name=MODEL_NAME, reply=MODEL_REPLY):
        self.model_name = model_name
        self.reply = reply
        self.requests = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._build_handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def model_requests(self):
        return [
            request
            for request in self.requests
            if request["method"] == "GET" and request["path"].rstrip("/") == "/v1/models"
        ]

    @property
    def chat_requests(self):
        return [
            request
            for request in self.requests
            if request["method"] == "POST"
            and request["path"].rstrip("/") == "/v1/chat/completions"
        ]

    @staticmethod
    def _send_json(handler, status, payload):
        raw = json.dumps(payload).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    def _build_handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                owner.requests.append(
                    {"method": "GET", "path": self.path, "headers": dict(self.headers)}
                )
                if self.path.rstrip("/") == "/v1/models":
                    owner._send_json(
                        self,
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": owner.model_name,
                                    "object": "model",
                                    "created": 0,
                                    "owned_by": "local",
                                }
                            ],
                        },
                    )
                else:
                    owner._send_json(self, 404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (ValueError, UnicodeError):
                    body = {}
                owner.requests.append(
                    {
                        "method": "POST",
                        "path": self.path,
                        "body": body,
                        "headers": dict(self.headers),
                    }
                )
                if self.path.rstrip("/") != "/v1/chat/completions":
                    owner._send_json(self, 404, {"error": {"message": "not found"}})
                    return
                owner._send_json(
                    self,
                    200,
                    {
                        "id": "chatcmpl-e2e-local",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": owner.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": owner.reply,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": dict(MODEL_USAGE),
                    },
                )

        return Handler


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


_SERVER_CODE = (
    "import sys, uvicorn\n"
    "from aegis_agent.service import create_app\n"
    "app = create_app(db_path=sys.argv[1], console_runtime=True)\n"
    "uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[2]), "
    "log_level='warning', access_log=False)\n"
)


def _hermetic_env():
    env = os.environ.copy()
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "BAILIAN_API_KEY",
        "DEEPSEEK_API_KEY",
        "AEGIS_SERVICE_TOKEN",
        "AEGIS_SERVICE_TOKENS",
        "AEGIS_REQUIRE_AUTH",
        "AEGIS_APPROVAL_TIMEOUT",
        "AEGIS_APPROVAL_TIMEOUT_SECONDS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(name, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + pythonpath if pythonpath else "")
    return env


def _read_log_tail(path):
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "<no log available>"
    return text[-1500:] if text else "<empty log>"


def _wait_for_console(base_url, proc, log_path, timeout=30.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(
                f"console server exited before becoming ready (exit code {code}); "
                f"log tail: {_read_log_tail(log_path)}"
            )
        try:
            request = urllib.request.Request(base_url + "/", method="GET")
            with opener.open(request, timeout=2.0) as response:
                if response.status == 200:
                    body = response.read(4096).decode("utf-8", "replace")
                    if "AegisAgent" in body:
                        return
                    last_error = "homepage did not contain AegisAgent"
                else:
                    last_error = f"HTTP {response.status}"
        except Exception as exc:  # connection refused while uvicorn starts
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.15)
    raise TimeoutError(
        f"console server was not ready within {timeout:.1f}s at {base_url} "
        f"(last error: {last_error}); log tail: {_read_log_tail(log_path)}"
    )


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"rep_{report.when}", report)


@pytest.fixture
def fake_model():
    server = FakeOpenAIServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def console_service():
    """Start an isolated console server subprocess on a free loopback port."""
    port = _free_port()
    work_dir = Path(tempfile.gettempdir()) / f"aegis-console-e2e-{uuid.uuid4().hex}"
    work_dir.mkdir()
    db_path = work_dir / "e2e-console.db"
    log_path = work_dir / "uvicorn.log"
    env = _hermetic_env()
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-c", _SERVER_CODE, str(db_path), str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_for_console(base_url, proc, log_path)
        yield {
            "url": base_url,
            "port": port,
            "db_path": db_path,
            "proc": proc,
            "log_path": log_path,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)
        log_file.close()
        shutil.rmtree(work_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def browser():
    if sync_playwright is None:
        pytest.skip("playwright is not installed; install the e2e extra")
    with sync_playwright() as playwright:
        channel = os.environ.get("AEGIS_E2E_CHANNEL", "msedge").strip()
        if channel.lower() in {"", "chromium", "bundled", "none"}:
            browser = playwright.chromium.launch(headless=True)
        else:
            browser = playwright.chromium.launch(channel=channel, headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(browser, request):
    context = browser.new_context(
        viewport={"width": 1440, "height": 1100},
        locale="zh-CN",
    )
    page = context.new_page()
    page.set_default_timeout(15000)
    page.set_default_navigation_timeout(30000)
    try:
        yield page
    finally:
        report = getattr(request.node, "rep_call", None)
        if report is not None and report.failed:
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)[-160:]
            try:
                page.screenshot(path=str(ARTIFACTS_DIR / f"{safe_name}.png"), full_page=True)
            except Exception:
                pass
        context.close()