"""R7 sanitization tests: external error surfaces must not leak raw exception text."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

MARKERS = (
    "sk-FAKEKEY-1234567890",
    r"C:\secret\path",
    "SELECT * FROM secrets",
)


def _marker_exception():
    return RuntimeError(
        "api_key=sk-FAKEKEY-1234567890 path=C:\\secret\\path "
        "sql=SELECT * FROM secrets"
    )


def _assert_sanitized(text: str) -> None:
    for marker in MARKERS:
        assert marker not in text
    assert "Traceback" not in text


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-r7-sanitize-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _FailingRunner:
    def __call__(self, input_value, cancellation_token):
        raise _marker_exception()


class _RecordingRunner:
    def __init__(self):
        self.inputs = []

    def __call__(self, input_value, cancellation_token):
        self.inputs.append(input_value)
        return {"echo": input_value}


def _attach_tool_info(func, name, *, side_effect):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": False,
            }
        ],
        "side_effect": side_effect,
    }
    return func


def test_execution_service_stores_sanitized_run_error(run_dir):
    from aegis_agent.service import ExecutionService, RunStatus

    service = ExecutionService(run_dir / "runs.db", runner=_FailingRunner())
    try:
        created = service.submit("input")
        done = service.wait_for_terminal(created.id, timeout=3.0)
        assert done is not None
        assert done.status is RunStatus.failed
        assert done.error == "RuntimeError: execution failed"
        _assert_sanitized(done.error or "")
    finally:
        service.close()


def test_error_formatters_drop_raw_exception_details():
    from aegis_agent.errors import format_error_code, format_aegis_agent_error

    exc = _marker_exception()

    text = format_aegis_agent_error(exc, "execute tool", default_code="LA-TOOL")
    assert text.startswith("[LA-TOOL]")
    assert "Guidance:" in text
    assert "Details:" not in text
    _assert_sanitized(text)

    code_text = format_error_code("LA-TOOL", exc)
    assert code_text.startswith("[LA-TOOL]")
    assert "Guidance:" in code_text
    _assert_sanitized(code_text)


def test_tool_dispatch_error_is_sanitized():
    from aegis_agent.tools import AsyncToolDispatcher, SIDE_EFFECT_READ_ONLY

    def failing(value="x"):
        raise _marker_exception()

    _attach_tool_info(failing, "failing", side_effect=SIDE_EFFECT_READ_ONLY)
    dispatcher = AsyncToolDispatcher(
        {"failing": failing}, {"failing": failing.tool_info}
    )

    result = asyncio.run(dispatcher.dispatch("failing", {"value": "ARG_SECRET_XYZ"}))
    assert isinstance(result, str)
    assert "[LA-TOOL]" in result
    assert "RuntimeError" in result
    assert "ARG_SECRET_XYZ" not in result
    _assert_sanitized(result)


def test_tool_dispatch_error_does_not_leak_arguments_or_sql():
    from aegis_agent.tools import AsyncToolDispatcher, SIDE_EFFECT_READ_ONLY

    def query(value="x"):
        raise ValueError(
            f"query failed: {value} api_key=sk-FAKEKEY-1234567890 "
            "path=C:\\secret\\path sql=SELECT * FROM secrets"
        )

    _attach_tool_info(query, "query", side_effect=SIDE_EFFECT_READ_ONLY)
    dispatcher = AsyncToolDispatcher(
        {"query": query}, {"query": query.tool_info}
    )

    result = asyncio.run(
        dispatcher.dispatch("query", {"value": "SELECT * FROM secrets"})
    )
    assert isinstance(result, str)
    assert "[LA-TOOL]" in result
    assert "ValueError" in result
    _assert_sanitized(result)


def test_service_create_run_503_detail_is_generic(run_dir, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from aegis_agent.service import create_app

    app = create_app(
        run_dir / "service.db",
        runner=_RecordingRunner(),
        start=False,
    )

    def broken_submit(*args, **kwargs):
        raise _marker_exception()

    app.state.service.submit = broken_submit
    try:
        with TestClient(app) as client:
            response = client.post("/runs", json={"input": "hello"})
            assert response.status_code == 503
            assert response.json()["detail"] == "execution service unavailable"
            _assert_sanitized(response.text)
    finally:
        app.state.service.close()