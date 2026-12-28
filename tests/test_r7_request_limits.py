"""R7 request-size limit tests for the AegisAgent HTTP service."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

ENV_KEYS = (
    "AEGIS_MAX_REQUEST_BYTES",
    "AEGIS_SERVICE_TOKENS",
    "AEGIS_SERVICE_TOKEN",
    "AEGIS_SERVICE_SUBJECT",
    "AEGIS_REQUIRE_AUTH",
)


class _RecordingRunner:
    def __init__(self):
        self.inputs = []

    def __call__(self, input_value, cancellation_token):
        self.inputs.append(input_value)
        return {"echo": input_value}


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-r7-limits-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def _test_client(app):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(app)


def _make_app(run_dir, **kwargs):
    from aegis_agent.service import create_app

    return create_app(run_dir / "runs.db", runner=_RecordingRunner(), **kwargs)


def test_oversized_body_returns_413_without_creating_run(run_dir, monkeypatch):
    monkeypatch.setenv("AEGIS_MAX_REQUEST_BYTES", "128")
    app = _make_app(run_dir, start=False)
    try:
        with _test_client(app) as client:
            payload = b'{"input":"' + b"x" * 500 + b'"}'
            response = client.post(
                "/runs",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 413
            assert response.json() == {"detail": "request body too large"}
            assert app.state.service.store.list_runs() == []
    finally:
        app.state.service.close()


def test_chunked_oversized_body_without_content_length_returns_413(
    run_dir, monkeypatch
):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv("AEGIS_MAX_REQUEST_BYTES", "128")
    app = _make_app(run_dir, start=False)

    async def body_chunks():
        yield b'{"input":"'
        for _ in range(10):
            yield b"x" * 50
        yield b'"}'

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.post(
                "/runs",
                content=body_chunks(),
                headers={"Content-Type": "application/json"},
            )
            assert "content-length" not in {
                key.lower() for key in response.request.headers
            }
            return response

    try:
        response = asyncio.run(scenario())
        assert response.status_code == 413
        assert response.json() == {"detail": "request body too large"}
        assert app.state.service.store.list_runs() == []
    finally:
        app.state.service.close()


def test_lying_content_length_is_rejected_while_accumulating(
    run_dir, monkeypatch
):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv("AEGIS_MAX_REQUEST_BYTES", "128")
    app = _make_app(run_dir, start=False)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            # httpx normally sets a truthful Content-Length for bytes content,
            # so override it with a small value while streaming chunks.
            async def body():
                yield b'{"input":"'
                for _ in range(10):
                    yield b"y" * 50
                yield b'"}'

            response = await client.post(
                "/runs",
                content=body(),
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": "10",
                },
            )
            return response

    try:
        response = asyncio.run(scenario())
        assert response.status_code == 413
        assert app.state.service.store.list_runs() == []
    finally:
        app.state.service.close()


def test_default_limit_rejects_body_over_one_mebibyte(run_dir):
    app = _make_app(run_dir, start=False)
    try:
        with _test_client(app) as client:
            response = client.post(
                "/runs",
                content=b"x" * (1_048_576 + 1),
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 413
            assert app.state.service.store.list_runs() == []
    finally:
        app.state.service.close()


def test_normal_request_and_sse_get_pass_through_limits(run_dir):
    app = _make_app(run_dir, start=True)
    try:
        with _test_client(app) as client:
            created = client.post("/runs", json={"input": "hello"})
            assert created.status_code == 202
            run_id = created.json()["id"]
            record = app.state.service.wait_for_terminal(run_id, timeout=3.0)
            assert record is not None
            assert record.status.value == "succeeded"

            fetched = client.get(f"/runs/{run_id}")
            assert fetched.status_code == 200

            stream = client.get(f"/runs/{run_id}/events")
            assert stream.status_code == 200
            assert "text/event-stream" in stream.headers["content-type"]
            assert "data:" in stream.text
    finally:
        app.state.service.close()


def test_overlong_idempotency_keys_rejected(run_dir):
    app = _make_app(run_dir, start=False)
    try:
        with _test_client(app) as client:
            body_response = client.post(
                "/runs",
                json={"input": "x", "idempotency_key": "k" * 257},
            )
            assert body_response.status_code == 422

            header_response = client.post(
                "/runs",
                json={"input": "x"},
                headers={"Idempotency-Key": "k" * 257},
            )
            assert header_response.status_code == 422
            assert "Idempotency-Key" in header_response.json()["detail"]

            accepted = client.post(
                "/runs",
                json={"input": "x"},
                headers={"Idempotency-Key": "k" * 256},
            )
            assert accepted.status_code == 202
            runs = app.state.service.store.list_runs()
            assert len(runs) == 1
            assert runs[0].idempotency_key == "k" * 256
    finally:
        app.state.service.close()


def test_approval_fields_are_length_capped(run_dir):
    app = _make_app(run_dir, start=False)
    try:
        with _test_client(app) as client:
            too_long = client.post(
                "/runs/run_missing/approvals/ap_missing",
                json={
                    "decision": "reject",
                    "reason": "r" * 513,
                    "actor": "a" * 513,
                },
            )
            assert too_long.status_code == 422

            within_limit = client.post(
                "/runs/run_missing/approvals/ap_missing",
                json={
                    "decision": "reject",
                    "reason": "r" * 512,
                    "actor": "a" * 512,
                },
            )
            assert within_limit.status_code == 404
    finally:
        app.state.service.close()