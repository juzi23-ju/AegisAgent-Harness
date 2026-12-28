"""Console integration tests backed by local loopback fake servers.

Every test starts only local loopback servers (a fake OpenAI-compatible HTTP
model server and, for the MCP test, a temporary MCP echo server subprocess).
No real API key, external network access, or model environment variable is
used, and every spawned server/process is stopped during fixture teardown.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from uuid import uuid4

import pytest

from aegis_agent.core import AegisAgent
from aegis_agent.service import RunStatus, create_app
from aegis_agent.service.console import ConsoleRuntime

MODEL_NAME = "fake-model"
MODEL_USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


class FakeOpenAIServer:
    """Threaded local HTTP server implementing GET /v1/models and /v1/chat/completions."""

    def __init__(self):
        self.requests = []
        self.responder = None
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
    def chat_requests(self):
        return [
            request
            for request in self.requests
            if request["method"] == "POST" and request["path"].rstrip("/") == "/v1/chat/completions"
        ]

    def _respond_message(self, body):
        response = self.responder(body) if self.responder is not None else "fake reply content"
        if isinstance(response, dict):
            message = dict(response)
            message.setdefault("role", "assistant")
            message.setdefault("content", None)
            return message
        return {"role": "assistant", "content": str(response)}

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
                                    "id": MODEL_NAME,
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
                message = owner._respond_message(body)
                owner._send_json(
                    self,
                    200,
                    {
                        "id": "chatcmpl-local",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": MODEL_NAME,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                            }
                        ],
                        "usage": dict(MODEL_USAGE),
                    },
                )

        return Handler


def _last_user_content(body):
    for message in reversed(body.get("messages", [])):
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


_MCP_ECHO_SERVER_SCRIPT = """\
import sys

HOST = "127.0.0.1"
PORT = int(sys.argv[1])

try:
    # mcp 2.x renamed FastMCP to MCPServer.
    from mcp.server.mcpserver import MCPServer as _Server

    server = _Server("EchoTestServer")

    def run_server():
        server.run(transport="streamable-http", host=HOST, port=PORT)

except ImportError:
    from mcp.server.fastmcp import FastMCP as _Server

    server = _Server("EchoTestServer", host=HOST, port=PORT)

    def run_server():
        server.run(transport="streamable-http")


@server.tool()
def echo(text: str) -> str:
    \"\"\"Echo text back.\"\"\"
    return text


if __name__ == "__main__":
    run_server()
"""


def _read_log_tail(path):
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "<no log available>"
    return text[-1500:] if text else "<empty log>"


def _wait_for_mcp_ready(proc, port, log_path, timeout=20.0):
    probe_url = f"http://127.0.0.1:{port}/mcp"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(
                f"local MCP server exited before becoming ready (exit code {code}); "
                f"log tail: {_read_log_tail(log_path)}"
            )
        try:
            opener.open(urllib.request.Request(probe_url, method="GET"), timeout=1.0).close()
            return
        except urllib.error.HTTPError:
            # A bare GET to the Streamable HTTP endpoint returns 406/400 once
            # the ASGI server is serving requests; any HTTP response means ready.
            return
        except Exception as exc:  # connection refused while uvicorn starts
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.1)
    raise TimeoutError(
        f"local MCP server was not ready within {timeout:.1f}s on 127.0.0.1:{port} "
        f"(last error: {last_error}); log tail: {_read_log_tail(log_path)}"
    )


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch):
    """Keep tests hermetic: no model/auth keys or proxy settings from the environment."""
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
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
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


@pytest.fixture
def fake_model():
    server = FakeOpenAIServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def local_mcp_server(tmp_path):
    port = _free_port()
    script_path = tmp_path / "echo_mcp_server.py"
    script_path.write_text(_MCP_ECHO_SERVER_SCRIPT, encoding="utf-8")
    log_path = tmp_path / "echo_mcp_server.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path), str(port)],
            cwd=str(tmp_path),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_mcp_ready(proc, port, log_path, timeout=20.0)
            yield {"url": f"http://127.0.0.1:{port}/mcp", "proc": proc, "log_path": log_path}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def _make_console_app(tmp_path, filename, **kwargs):
    return create_app(tmp_path / filename, console_runtime=True, **kwargs)


def _assert_no_secret(response_or_text, *secrets):
    text = response_or_text.text if hasattr(response_or_text, "text") else str(response_or_text)
    for secret in secrets:
        assert secret not in text, "response leaked a test credential"


def _create_model(client, fake_model, api_key):
    response = client.post(
        "/platform/models",
        json={
            "name": "fake-model-connection",
            "model": MODEL_NAME,
            "base_url": fake_model.base_url,
            "api_key": api_key,
        },
    )
    assert response.status_code == 200, response.text
    _assert_no_secret(response, api_key)
    body = response.json()
    assert body.get("has_key") is True
    assert "api_key" not in body
    return body["id"]


def _create_agent(client, model_id, name, *secrets, **extra):
    payload = {"name": name, "model_id": model_id, "instructions": "Deterministic integration test agent."}
    payload.update(extra)
    response = client.post("/platform/agents", json=payload)
    assert response.status_code == 200, response.text
    _assert_no_secret(response, *secrets)
    return response.json()["id"]


def _submit_and_wait(app, client, payload, timeout=20.0):
    response = client.post("/platform/execute", json=payload)
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    record = app.state.service.wait_for_terminal(run_id, timeout=timeout)
    assert record is not None, f"run {run_id} did not reach a terminal state within {timeout}s"
    return run_id, record, response


def test_fake_model_connection_and_agent_execution(tmp_path, fake_model):
    secret = "sk-model-secret-integration-001"
    app = _make_console_app(tmp_path, "model.db")
    with _client(app) as client:
        model_id = _create_model(client, fake_model, secret)

        test_response = client.post(f"/platform/models/{model_id}/test")
        assert test_response.status_code == 200
        _assert_no_secret(test_response, secret)
        test_body = test_response.json()
        assert test_body["ok"] is True
        assert test_body["status"] == 200
        assert test_body["model_found"] is True
        assert test_body["models_count"] == 1

        # The console binds model/base_url/api_key through AegisAgent's default
        # OpenAI-compatible client (openai.OpenAI with explicit base_url), not
        # LiteLLM, so the arbitrary local model id "fake-model" works directly
        # against http://127.0.0.1:<port>/v1 without an "openai/" prefix.
        agent_id = _create_agent(client, model_id, "agent-one", secret)
        run_id, record, execute_response = _submit_and_wait(
            app,
            client,
            {
                "query": "hello fake model",
                "agent_id": agent_id,
                "idempotency_key": f"model-run-{uuid4().hex}",
            },
        )
        _assert_no_secret(execute_response, secret)
        assert record.status == RunStatus.succeeded, record.error

        result = record.to_dict()["result"]
        assert result["content"] == "fake reply content"
        assert result["error"] is None
        assert result["usage"] == MODEL_USAGE
        trace = result["trace"]
        assert isinstance(trace, list) and trace
        trace_types = [event["type"] for event in trace]
        assert "model_request" in trace_types
        assert "model_response" in trace_types
        assert "run_end" in trace_types

        run_response = client.get(f"/runs/{run_id}")
        assert run_response.status_code == 200
        _assert_no_secret(run_response, secret)
        assert run_response.json()["status"] == "succeeded"

        events_response = client.get(f"/runs/{run_id}/events")
        assert events_response.status_code == 200
        _assert_no_secret(events_response, secret)
        assert "event: run.succeeded" in events_response.text
        assert "event: agent.before_run" in events_response.text

        state_response = client.get("/platform/state")
        assert state_response.status_code == 200
        _assert_no_secret(state_response, secret)

        model_requests = [
            request
            for request in fake_model.requests
            if request["method"] == "GET" and request["path"].rstrip("/") == "/v1/models"
        ]
        assert model_requests, "connection test must call GET /v1/models"
        assert model_requests[-1]["headers"].get("Authorization") == f"Bearer {secret}"
        assert len(fake_model.chat_requests) == 1


def test_workflow_runs_two_dependent_agents(tmp_path, fake_model):
    secret = "sk-workflow-secret-integration-002"

    def responder(body):
        last = _last_user_content(body)
        if last.startswith("STEP-ONE"):
            return "ALPHA-ONE"
        if last.startswith("STEP-TWO"):
            return "SECOND-REPLY"
        raise AssertionError(f"unexpected workflow model input: {last[:100]!r}")

    fake_model.responder = responder
    app = _make_console_app(tmp_path, "workflow.db")
    with _client(app) as client:
        model_id = _create_model(client, fake_model, secret)
        first_agent_id = _create_agent(client, model_id, "workflow-first", secret)
        second_agent_id = _create_agent(client, model_id, "workflow-second", secret)
        workflow_response = client.post(
            "/platform/workflows",
            json={
                "name": "two-step-workflow",
                "steps": [
                    {
                        "name": "first",
                        "agent_id": first_agent_id,
                        "depends_on": [],
                        "instruction": "STEP-ONE produce the first result",
                    },
                    {
                        "name": "second",
                        "agent_id": second_agent_id,
                        "depends_on": ["first"],
                        "instruction": "STEP-TWO consume the previous result",
                    },
                ],
            },
        )
        assert workflow_response.status_code == 200, workflow_response.text
        _assert_no_secret(workflow_response, secret)
        workflow_id = workflow_response.json()["id"]

        run_id, record, execute_response = _submit_and_wait(
            app,
            client,
            {
                "mode": "workflow",
                "workflow_id": workflow_id,
                "query": "run both workflow steps",
                "idempotency_key": f"workflow-run-{uuid4().hex}",
            },
        )
        _assert_no_secret(execute_response, secret)
        assert record.status == RunStatus.succeeded, record.error

        result = record.to_dict()["result"]
        steps = result["steps"]
        assert [step["name"] for step in steps] == ["first", "second"]
        assert all(step["error"] is None for step in steps)
        assert steps[0]["content"] == "ALPHA-ONE"
        assert steps[1]["content"] == "SECOND-REPLY"

        bodies = [request["body"] for request in fake_model.chat_requests]
        assert len(bodies) == 2
        first_input = _last_user_content(bodies[0])
        second_input = _last_user_content(bodies[1])
        assert first_input.startswith("STEP-ONE")
        assert second_input.startswith("STEP-TWO")
        assert "ALPHA-ONE" in second_input, "second step input must include the first step result"

        events_response = client.get(f"/runs/{run_id}/events")
        assert events_response.status_code == 200
        _assert_no_secret(events_response, secret)
        assert "event: run.succeeded" in events_response.text


def test_evaluation_counts_passed_and_failed_cases(tmp_path, fake_model):
    secret = "sk-evaluation-secret-integration-003"

    def responder(body):
        last = _last_user_content(body)
        if "case-pass" in last:
            return "ALPHA-ONE"
        if "case-fail" in last:
            return "BETA-ANSWER"
        raise AssertionError(f"unexpected evaluation model input: {last[:100]!r}")

    fake_model.responder = responder
    app = _make_console_app(tmp_path, "evaluation.db")
    with _client(app) as client:
        model_id = _create_model(client, fake_model, secret)
        agent_id = _create_agent(client, model_id, "evaluation-agent", secret)
        evaluation_response = client.post(
            "/platform/evaluations",
            json={
                "name": "evaluation-suite",
                "agent_id": agent_id,
                "cases": [
                    {
                        "name": "hit",
                        "query": "case-pass please",
                        "expected": "ALPHA-ONE",
                    },
                    {
                        "name": "miss",
                        "query": "case-fail please",
                        "expected": "MISSING-EXPECTED-TEXT",
                    },
                ],
            },
        )
        assert evaluation_response.status_code == 200, evaluation_response.text
        _assert_no_secret(evaluation_response, secret)
        evaluation_id = evaluation_response.json()["id"]

        run_id, record, execute_response = _submit_and_wait(
            app,
            client,
            {
                "mode": "evaluation",
                "evaluation_id": evaluation_id,
                "idempotency_key": f"evaluation-run-{uuid4().hex}",
            },
        )
        _assert_no_secret(execute_response, secret)
        assert record.status == RunStatus.succeeded, record.error

        report = record.to_dict()["result"]
        assert report["total"] == 2
        assert report["passed"] == 1
        assert report["failed"] == 1
        cases = {case["name"]: case for case in report["results"]}
        assert cases["hit"]["passed"] is True
        assert cases["hit"]["content"] == "ALPHA-ONE"
        assert cases["miss"]["passed"] is False
        assert cases["miss"]["content"] == "BETA-ANSWER"
        assert any("MISSING-EXPECTED-TEXT" in failure for failure in cases["miss"]["failures"])

        events_response = client.get(f"/runs/{run_id}/events")
        assert events_response.status_code == 200
        _assert_no_secret(events_response, secret)
        assert "event: run.succeeded" in events_response.text


def test_mcp_local_echo_discovery_registration_and_call(tmp_path, fake_model, local_mcp_server):
    model_secret = "sk-mcp-model-secret-integration-004"
    mcp_secret = "sk-mcp-server-secret-integration-004"
    app = _make_console_app(tmp_path, "mcp.db")
    with _client(app) as client:
        model_id = _create_model(client, fake_model, model_secret)
        mcp_response = client.post(
            "/platform/mcp",
            json={
                "name": "local-echo",
                "url": local_mcp_server["url"],
                "transport": "streamable-http",
                "api_key": mcp_secret,
            },
        )
        assert mcp_response.status_code == 200, mcp_response.text
        _assert_no_secret(mcp_response, model_secret, mcp_secret)
        mcp_body = mcp_response.json()
        assert mcp_body.get("has_key") is True
        assert "api_key" not in mcp_body
        mcp_id = mcp_body["id"]

        test_response = client.post(f"/platform/mcp/{mcp_id}/test")
        assert test_response.status_code == 200
        _assert_no_secret(test_response, model_secret, mcp_secret)
        test_body = test_response.json()
        assert test_body["ok"] is True
        assert test_body["count"] == 1
        assert [tool["name"] for tool in test_body["tools"]] == ["echo"]
        assert test_body["tools"][0]["description"] == "Echo text back."

        agent_id = _create_agent(client, model_id, "mcp-agent", model_secret, mcp_secret, mcp_ids=[mcp_id])

        # Execute once through the console to obtain a real run id for the
        # make_agent token and to exercise the MCP-bound agent end to end.
        run_id, record, execute_response = _submit_and_wait(
            app,
            client,
            {
                "query": "hello with local mcp",
                "agent_id": agent_id,
                "idempotency_key": f"mcp-run-{uuid4().hex}",
            },
        )
        _assert_no_secret(execute_response, model_secret, mcp_secret)
        assert record.status == RunStatus.succeeded, record.error

        runtime = app.state.service.runner
        assert isinstance(runtime, ConsoleRuntime)
        # Auth environment variables are cleared by the autouse fixture, so
        # dev auth maps the caller to the "local-dev" owner.
        owner = "local-dev"
        token = SimpleNamespace(run_id=run_id)
        agent, config = runtime.make_agent(owner, agent_id, token)
        assert config["name"] == "mcp-agent"

        registered = {
            name: function
            for name, function in agent.tool_registry.function_mappings.items()
            if name.startswith("mcp_")
        }
        assert "mcp_0_echo" in registered, f"registered MCP tools: {sorted(registered)}"
        mcp_tool = registered["mcp_0_echo"]
        assert mcp_tool.tool_info["tool_name"] == "mcp_0_echo"
        assert mcp_tool.tool_info["side_effect"] == "external"
        params = {param["name"]: param for param in mcp_tool.tool_info["tool_params"]}
        assert "text" in params and params["text"]["required"] is True

        echo_result = asyncio.run(mcp_tool(text="loopback-echo-payload"))
        assert echo_result == "loopback-echo-payload"

        state_response = client.get("/platform/state")
        assert state_response.status_code == 200
        _assert_no_secret(state_response, model_secret, mcp_secret)


def test_approval_console_flow_approve_and_succeed(tmp_path, fake_model, monkeypatch):
    secret = "sk-approval-secret-integration-005"

    def responder(body):
        messages = body.get("messages", [])
        if not any(message.get("role") == "tool" for message in messages):
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_charge_1",
                        "type": "function",
                        "function": {
                            "name": "charge_card",
                            "arguments": json.dumps({"amount": 100, "currency": "CNY"}),
                        },
                    }
                ],
            }
        return "charge-complete"

    fake_model.responder = responder
    side_effects = []

    def charge_card(amount: int, currency: str):
        side_effects.append({"amount": amount, "currency": currency})
        return {"charged": amount, "currency": currency}

    charge_card.tool_info = {
        "tool_name": "charge_card",
        "tool_description": "Charge a customer card; side-effecting write tool.",
        "tool_params": [
            {
                "name": "amount",
                "type": "integer",
                "description": "amount to charge",
                "required": True,
            },
            {
                "name": "currency",
                "type": "string",
                "description": "currency code",
                "required": True,
            },
        ],
        "side_effect": "write",
    }

    def patched_make_agent(self, owner, agent_id, token):
        config = self.registry.get(owner, "agents", agent_id)
        model = self.registry.get(owner, "models", config["model_id"])
        agent = AegisAgent(
            name=config["name"],
            instructions=config["instructions"],
            model=model["model"],
            base_url=model["base_url"],
            api_key=model["api_key"],
            tools=[charge_card],
            auto_discover_skills=False,
            session_store=self.registry.session_store(owner),
        )
        return agent, config

    monkeypatch.setattr(ConsoleRuntime, "make_agent", patched_make_agent)
    app = _make_console_app(tmp_path, "approval.db", approval_timeout=5.0)
    with _client(app) as client:
        model_id = _create_model(client, fake_model, secret)
        agent_id = _create_agent(client, model_id, "approval-agent", secret)

        execute_response = client.post(
            "/platform/execute",
            json={
                "query": "charge the card",
                "agent_id": agent_id,
                "idempotency_key": f"approval-run-{uuid4().hex}",
            },
        )
        assert execute_response.status_code == 202, execute_response.text
        _assert_no_secret(execute_response, secret)
        run_id = execute_response.json()["id"]

        pending = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            approvals_response = client.get("/platform/approvals")
            assert approvals_response.status_code == 200
            _assert_no_secret(approvals_response, secret)
            approvals = approvals_response.json()["approvals"]
            if approvals:
                pending = approvals[0]
                break
            time.sleep(0.05)
        assert pending is not None, "approval request did not become pending within 10s"
        assert pending["run_id"] == run_id
        assert pending["status"] == "pending"
        approval_id = pending["approval_id"]
        assert isinstance(approval_id, str) and approval_id.startswith("apr_")
        assert client.get(f"/runs/{run_id}").json()["status"] == "waiting_approval"
        assert side_effects == []

        decision_response = client.post(
            f"/runs/{run_id}/approvals/{approval_id}",
            json={"decision": "approve", "reason": "integration test approval", "actor": "tester"},
        )
        assert decision_response.status_code == 200, decision_response.text
        _assert_no_secret(decision_response, secret)
        decision_body = decision_response.json()
        assert decision_body["status"] == "approved"
        assert decision_body["approval_id"] == approval_id

        record = app.state.service.wait_for_terminal(run_id, timeout=15.0)
        assert record is not None
        assert record.status == RunStatus.succeeded, record.error
        result = record.to_dict()["result"]
        assert result["content"] == "charge-complete"
        assert side_effects == [{"amount": 100, "currency": "CNY"}]
        assert len(fake_model.chat_requests) == 2

        approvals_after = client.get("/platform/approvals")
        assert approvals_after.status_code == 200
        _assert_no_secret(approvals_after, secret)
        assert approvals_after.json()["approvals"] == []


def _client(app):
    from fastapi.testclient import TestClient

    return TestClient(app)
