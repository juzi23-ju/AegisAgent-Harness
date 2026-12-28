"""Regression tests for R6 review fixes (dispatcher order/cancel, auth fail-closed)."""

import asyncio
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import InMemoryIdempotencyStore
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)

AUTH_ENV_KEYS = (
    "AEGIS_SERVICE_TOKENS",
    "AEGIS_SERVICE_TOKEN",
    "AEGIS_SERVICE_SUBJECT",
    "AEGIS_REQUIRE_AUTH",
)


def _attach_tool_info(func, name, *, side_effect=SIDE_EFFECT_WRITE):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": True,
            },
        ],
        "side_effect": side_effect,
    }
    return func


def _make_context():
    return SecurityContext(
        user_id="alice",
        tenant_id="tenant-a",
        project_id="project-a",
        run_id="run-a",
        policy_version="policy-1",
        permissions=PermissionSet(
            allowed=frozenset({"tool.writer"}),
            max_risk=CapabilityRisk.DESTRUCTIVE,
        ),
        resources=frozenset(),
        network_allowed=False,
        sandbox_required=False,
    )


def _make_dispatcher(*tools, store=None, **kwargs):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    if store is not None:
        kwargs["idempotency_store"] = store
    return AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        **kwargs,
    )


def _issue_token(service, tool_name, params, context):
    return service.issue_for_tool(
        tool_name,
        params,
        context,
        session_id="s1",
    )


class _NoLookupStore:
    """Delegating store that hides peek/_entries from dispatcher lookup."""

    def __init__(self):
        self._inner = InMemoryIdempotencyStore()

    async def get_or_reserve(self, key):
        return await self._inner.get_or_reserve(key)

    async def release(self, key):
        return await self._inner.release(key)

    async def mark_unknown(self, key, reason=None):
        return await self._inner.mark_unknown(key, reason)

    async def complete(self, key, result):
        return await self._inner.complete(key, result)


class _Runner:
    def __call__(self, input_value, cancellation_token):
        return f"done:{input_value}"


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch):
    for name in AUTH_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def service_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-review-r6-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_concurrent_different_tokens_same_key_executes_once_only_owner_consumed():
    calls = []

    async def slow(value):
        calls.append(value)
        await asyncio.sleep(0.05)
        return "ok"

    _attach_tool_info(slow, "writer")
    service = ApprovalService()
    context = _make_context()
    dispatcher = _make_dispatcher(
        slow, approval_verifier=service.verifier()
    )
    params = {"value": "x"}
    token_a = _issue_token(service, "writer", params, context)
    token_b = _issue_token(service, "writer", params, context)

    async def scenario():
        return await asyncio.gather(
            dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=token_a,
                security_context=context,
            ),
            dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=token_b,
                security_context=context,
            ),
        )

    results = asyncio.run(scenario())

    assert results == ["ok", "ok"]
    assert calls == ["x"]
    consumed = [
        token
        for token in (token_a, token_b)
        if token.consumed_at is not None
    ]
    assert len(consumed) == 1
    loser = token_b if token_a.consumed_at is not None else token_a
    assert loser.consumed_at is None


@pytest.mark.parametrize("store_kind", ["lookup", "no_lookup"])
def test_cancel_during_approval_hook_releases_pending_and_token_unconsumed(store_kind):
    calls = []

    async def tool(value):
        calls.append(value)
        return "ok"

    _attach_tool_info(tool, "writer")
    service = ApprovalService()
    context = _make_context()
    params = {"value": "x"}
    hook_token = _issue_token(service, "writer", params, context)
    fresh_token = _issue_token(service, "writer", params, context)
    store = (
        InMemoryIdempotencyStore()
        if store_kind == "lookup"
        else _NoLookupStore()
    )

    async def scenario():
        started = asyncio.Event()
        never = asyncio.Event()
        hook_calls = []

        async def approval_hook(**kwargs):
            hook_calls.append(kwargs)
            started.set()
            await never.wait()
            return hook_token

        dispatcher = _make_dispatcher(
            tool,
            store=store,
            approval_verifier=service.verifier(),
            approval_hook=approval_hook,
        )
        key = dispatcher._build_idempotency_key("writer", params, "s1")
        task = asyncio.create_task(
            dispatcher.dispatch(
                "writer", params, session_id="s1", security_context=context
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert calls == []
        assert len(hook_calls) == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert calls == []
        assert hook_token.consumed_at is None
        inner = store if store_kind == "lookup" else store._inner
        assert key not in inner._entries

        result = await dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=fresh_token,
            security_context=context,
        )
        assert result == "ok"
        assert calls == ["x"]
        assert hook_token.consumed_at is None
        assert fresh_token.consumed_at is not None
        assert len(hook_calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("raw", "forbidden"),
    [
        ("alice", ["alice"]),
        ("alice:tok1,SECRET_NO_COLON", ["tok1", "SECRET_NO_COLON", "alice"]),
        ("alice:tok1,bob:", ["tok1", "bob", "alice"]),
        ("alice:tok1,:tok2", ["tok1", "tok2", "alice"]),
        (
            "alice:tok1,SECRET_NO_COLON,",
            ["tok1", "SECRET_NO_COLON", "alice"],
        ),
    ],
)
def test_malformed_service_tokens_fail_closed_without_echo(
    service_dir, monkeypatch, raw, forbidden
):
    pytest.importorskip("fastapi")
    from aegis_agent.service import create_app

    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", raw)
    with pytest.raises(RuntimeError) as excinfo:
        create_app(service_dir / "runs.db", runner=_Runner())

    message = str(excinfo.value)
    assert "AEGIS_SERVICE_TOKENS" in message
    for value in forbidden:
        assert value not in message


def test_valid_service_tokens_use_token_mode_and_ignore_trailing_comma(
    service_dir, monkeypatch
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from aegis_agent.service import create_app

    monkeypatch.setenv("AEGIS_SERVICE_TOKENS", "alice:tok1,")
    app = create_app(service_dir / "runs.db", runner=_Runner())
    with TestClient(app) as client:
        created = client.post(
            "/runs",
            json={"input": "hello"},
            headers={"Authorization": "Bearer tok1"},
        )
        assert created.status_code == 202
        assert created.headers["X-Auth-Mode"] == "token"


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_no_token_config_uses_dev_mode(service_dir, monkeypatch, raw):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from aegis_agent.service import create_app

    if raw is not None:
        monkeypatch.setenv("AEGIS_SERVICE_TOKENS", raw)
    app = create_app(service_dir / "runs.db", runner=_Runner())
    with TestClient(app) as client:
        created = client.post("/runs", json={"input": "hello"})
        assert created.status_code == 202
        assert created.headers["X-Auth-Mode"] == "dev"
