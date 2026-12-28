"""Tests for H3 phase 2 approval token closure (one-time approval boundary)."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError, InMemoryIdempotencyStore
from aegis_agent.security import (
    APPROVAL_TOKEN_SCHEMA_VERSION,
    DEFAULT_TOOL_VERSION,
    ApprovalService,
    ApprovalToken,
    SecurityContext,
    canonical_digest,
)
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_EXTERNAL,
    SIDE_EFFECT_UNKNOWN,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)

_MISSING = object()


def attach_tool_info(func, name, *, side_effect=_MISSING, version=None, required=True):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": required,
            },
        ],
    }
    if side_effect is not _MISSING:
        func.tool_info["side_effect"] = side_effect
    if version is not None:
        func.tool_info["tool_version"] = version
    return func


def make_sync_tool(name, *, side_effect=_MISSING, version=None, calls=None, result="ok"):
    def tool(value="default"):
        if calls is not None:
            calls.append(value)
        return result

    return attach_tool_info(tool, name, side_effect=side_effect, version=version)


def make_context(
    user_id="alice",
    *,
    allowed=("tool.writer", "tool.other", "tool.unannotated"),
    max_risk=CapabilityRisk.DESTRUCTIVE,
    **overrides,
):
    values = {
        "user_id": user_id,
        "tenant_id": "tenant-a",
        "project_id": "project-a",
        "run_id": "run-a",
        "policy_version": "policy-1",
        "permissions": PermissionSet(
            allowed=frozenset(allowed), max_risk=max_risk
        ),
        "resources": frozenset(),
        "network_allowed": False,
        "sandbox_required": False,
    }
    values.update(overrides)
    return SecurityContext(**values)


def make_dispatcher(*tools, store=None, **kwargs):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    if store is not None:
        kwargs["idempotency_store"] = store
    dispatcher = AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        **kwargs,
    )
    return dispatcher, registry


def issue_token(service, tool_name, params, context, *, session_id="s1", **kwargs):
    return service.issue_for_tool(
        tool_name,
        params,
        context,
        session_id=session_id,
        **kwargs,
    )


def test_valid_token_executes_once_and_binds_required_fields():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(
        tool,
        approval_verifier=service.verifier(),
    )
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)

    assert token.schema_version == APPROVAL_TOKEN_SCHEMA_VERSION
    assert isinstance(token.token_id, str) and token.token_id
    assert token.subject == token.user_id == "alice"
    assert token.tool_name == "writer"
    assert token.tool_version == DEFAULT_TOOL_VERSION
    assert token.arguments_digest == canonical_digest(params)
    assert token.idempotency_key == dispatcher._build_idempotency_key(
        "writer", params, "s1"
    )
    assert token.expires_at is not None
    assert token.signature and token.key_id
    assert not hasattr(service.verifier(), "issue")

    result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert result == "ok"
    assert calls == ["x"]
    assert token.consumed_at is not None


@pytest.mark.parametrize(
    "side_effect",
    [SIDE_EFFECT_WRITE, SIDE_EFFECT_EXTERNAL, SIDE_EFFECT_UNKNOWN],
)
def test_valid_token_executes_each_non_readonly_side_effect(side_effect):
    calls = []
    tool = make_sync_tool(
        "writer", side_effect=side_effect, calls=calls
    )
    service = ApprovalService()
    context = make_context(network_allowed=(side_effect == SIDE_EFFECT_EXTERNAL))
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)

    result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert result == "ok"
    assert calls == ["x"]
    assert token.consumed_at is not None


def test_forged_and_tampered_tokens_are_rejected_without_execution():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}

    forged = ApprovalToken(
        operation="writer",
        arguments_digest=canonical_digest(params),
        policy_version=context.policy_version,
        subject="alice",
        user_id="alice",
        tool_name="writer",
        tool_version=DEFAULT_TOOL_VERSION,
        idempotency_key=dispatcher._build_idempotency_key("writer", params, "s1"),
        expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
    )
    forged_result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=forged,
            security_context=context,
        )
    )
    assert "LA-APPROVAL" in forged_result
    assert "forged" in forged_result or "trusted" in forged_result
    assert calls == []

    valid = issue_token(service, "writer", params, context)
    tampered = ApprovalToken.from_dict(valid.to_dict())
    tampered.arguments_digest = canonical_digest({"value": "tampered"})
    tampered_result = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=tampered,
            security_context=context,
        )
    )
    assert "LA-APPROVAL" in tampered_result
    assert "signature" in tampered_result or "forged" in tampered_result
    assert calls == []
    assert valid.consumed_at is None


def test_changed_tool_is_rejected_and_token_is_not_consumed():
    calls = []
    writer = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    other = make_sync_tool("other", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(writer, other)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)

    rejected = asyncio.run(
        dispatcher.dispatch(
            "other",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "does not match" in rejected
    assert calls == []
    assert token.consumed_at is None

    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]


def test_changed_tool_version_is_rejected_and_token_is_not_consumed():
    calls = []
    tool = make_sync_tool(
        "writer", side_effect=SIDE_EFFECT_WRITE, version="2", calls=calls
    )
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    wrong_version_token = issue_token(
        service, "writer", params, context, tool_version="1"
    )

    rejected = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=wrong_version_token,
            security_context=context,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "does not match" in rejected
    assert calls == []
    assert wrong_version_token.consumed_at is None

    valid = issue_token(service, "writer", params, context, tool_version="2")
    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=valid,
            security_context=context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]


def test_changed_parameters_are_rejected_and_token_is_not_consumed():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    token = issue_token(service, "writer", {"value": "x"}, context)

    rejected = asyncio.run(
        dispatcher.dispatch(
            "writer",
            {"value": "y"},
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "does not match" in rejected
    assert calls == []
    assert token.consumed_at is None

    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            {"value": "x"},
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]


def test_changed_idempotency_key_is_rejected_and_token_is_not_consumed():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context, session_id="s1")

    rejected = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s2",
            approval_token=token,
            security_context=context,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "does not match" in rejected
    assert calls == []
    assert token.consumed_at is None

    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]


def test_changed_subject_identity_is_rejected_and_token_is_not_consumed():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    alice = make_context("alice")
    bob = make_context("bob")
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, alice)

    rejected = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=bob,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "does not match" in rejected
    assert calls == []
    assert token.consumed_at is None

    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=alice,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]


def test_expired_token_is_rejected_and_not_consumed():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    now = datetime.now(timezone.utc)
    service = ApprovalService(clock=lambda: now)
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(
        service, "writer", params, context, ttl_seconds=10
    )
    now = now + timedelta(seconds=11)

    rejected = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )

    assert "LA-APPROVAL" in rejected
    assert "expired" in rejected
    assert calls == []
    assert token.consumed_at is None
    with pytest.raises(PermissionError, match="expired"):
        token.verify(
            "writer",
            params,
            context,
            tool_name="writer",
            tool_version=DEFAULT_TOOL_VERSION,
            idempotency_key=token.idempotency_key,
        )


def test_repeated_consumption_is_rejected_even_for_copied_token():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)
    copied_token = ApprovalToken.from_dict(token.to_dict())
    assert copied_token is not token
    assert copied_token.consumed_at is None

    first = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert first == "ok"
    assert calls == ["x"]
    assert token.consumed_at is not None

    replay = asyncio.run(
        dispatcher.dispatch(
            "writer",
            {"value": "y"},
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert "LA-APPROVAL" in replay
    assert "consumed" in replay
    assert calls == ["x"]

    with pytest.raises(PermissionError, match="consumed"):
        copied_token.verify(
            "writer",
            params,
            context,
            tool_name="writer",
            tool_version=DEFAULT_TOOL_VERSION,
            idempotency_key=token.idempotency_key,
        )
    assert calls == ["x"]


def test_concurrent_same_token_only_one_succeeds():
    calls = []

    async def slow(value):
        calls.append(value)
        await asyncio.sleep(0.02)
        return "ok"

    attach_tool_info(slow, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(slow)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)

    async def scenario():
        return await asyncio.gather(
            *[
                dispatcher.dispatch(
                    "writer",
                    params,
                    session_id="s1",
                    approval_token=token,
                    security_context=context,
                )
                for _ in range(5)
            ]
        )

    results = asyncio.run(scenario())

    assert calls == ["x"]
    assert sum(1 for item in results if item == "ok") == 1
    rejected = [item for item in results if isinstance(item, str) and "LA-APPROVAL" in item]
    assert len(rejected) == 4
    assert all("consumed" in item or "rejected" in item for item in rejected)
    assert token.consumed_at is not None


def test_concurrent_fast_sync_tool_same_token_only_one_succeeds():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)

    async def scenario():
        return await asyncio.gather(
            *[
                dispatcher.dispatch(
                    "writer",
                    params,
                    session_id="s1",
                    approval_token=token,
                    security_context=context,
                )
                for _ in range(4)
            ]
        )

    results = asyncio.run(scenario())

    assert calls == ["x"]
    assert sum(1 for item in results if item == "ok") == 1
    assert sum(
        1 for item in results if isinstance(item, str) and "LA-APPROVAL" in item
    ) == 3


def test_unauthorized_request_does_not_consume_token_or_reserve_key():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    store = InMemoryIdempotencyStore()
    service = ApprovalService()
    authorized_context = make_context()
    restricted_context = make_context(allowed=("tool.read",))
    dispatcher, _ = make_dispatcher(tool, store=store)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, authorized_context)
    key = dispatcher._build_idempotency_key("writer", params, "s1")

    denied = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=restricted_context,
        )
    )

    assert "LA-POLICY" in denied
    assert calls == []
    assert token.consumed_at is None
    assert key not in store._entries

    accepted = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=token,
            security_context=authorized_context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]
    assert token.consumed_at is not None


def test_unannotated_tool_cannot_bypass_approval():
    calls = []

    def unannotated(value="default"):
        calls.append(value)
        return "ok"

    attach_tool_info(unannotated, "unannotated", side_effect=_MISSING)
    store = InMemoryIdempotencyStore()
    service = ApprovalService()
    context = make_context()
    dispatcher, registry = make_dispatcher(unannotated, store=store)
    params = {"value": "x"}
    assert registry.function_info["unannotated"]["side_effect"] == SIDE_EFFECT_UNKNOWN

    blocked = asyncio.run(
        dispatcher.dispatch(
            "unannotated",
            params,
            session_id="s1",
            security_context=context,
        )
    )
    assert "LA-APPROVAL" in blocked
    assert calls == []

    bogus = asyncio.run(
        dispatcher.dispatch(
            "unannotated",
            params,
            session_id="s1",
            approval_token="phase2-approved",
            security_context=context,
        )
    )
    assert "LA-APPROVAL" in bogus
    assert calls == []

    key = dispatcher._build_idempotency_key("unannotated", params, "s1")
    assert key not in store._entries

    token = issue_token(service, "unannotated", params, context)
    accepted = asyncio.run(
        dispatcher.dispatch(
            "unannotated",
            params,
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
    )
    assert accepted == "ok"
    assert calls == ["x"]
    assert token.consumed_at is not None


def test_h2_hit_returns_original_result_without_consuming_new_token():
    calls = []
    tool = make_sync_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(tool)
    params = {"value": "x"}
    first_token = issue_token(service, "writer", params, context)
    second_token = issue_token(service, "writer", params, context)

    first = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=first_token,
            security_context=context,
        )
    )
    assert first == "ok"
    assert calls == ["x"]
    assert second_token.consumed_at is None

    cached = asyncio.run(
        dispatcher.dispatch(
            "writer",
            params,
            session_id="s1",
            approval_token=second_token,
            security_context=context,
        )
    )
    assert cached == "ok"
    assert calls == ["x"]
    assert second_token.consumed_at is None

    # The untouched token is still valid and can be consumed later.
    second_token.verify(
        "writer",
        params,
        context,
        tool_name="writer",
        tool_version=DEFAULT_TOOL_VERSION,
        idempotency_key=second_token.idempotency_key,
    )
    assert second_token.consumed_at is not None


def test_unknown_h2_hit_returns_unknown_without_consuming_fresh_token():
    calls = []

    async def slow(value):
        calls.append(value)
        await asyncio.sleep(1)
        return "late"

    attach_tool_info(slow, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(slow)
    params = {"value": "x"}
    first_token = issue_token(service, "writer", params, context)
    fresh_token = issue_token(service, "writer", params, context)

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                timeout=0.02,
                approval_token=first_token,
                security_context=context,
            )
        assert first_token.consumed_at is not None
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=fresh_token,
                security_context=context,
            )
        assert fresh_token.consumed_at is None
        # The fresh token is still valid after the unknown hit.
        fresh_token.verify(
            "writer",
            params,
            context,
            tool_name="writer",
            tool_version=DEFAULT_TOOL_VERSION,
            idempotency_key=fresh_token.idempotency_key,
        )
        assert fresh_token.consumed_at is not None

    asyncio.run(scenario())
    assert calls == ["x"]


def test_consumed_then_timeout_unknown_does_not_rerun_and_token_unusable():
    calls = []

    async def slow(value):
        calls.append(value)
        await asyncio.sleep(1)
        return "late"

    attach_tool_info(slow, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(slow)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)
    fresh_token = issue_token(service, "writer", params, context)
    key = dispatcher._build_idempotency_key("writer", params, "s1")

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                timeout=0.02,
                approval_token=token,
            security_context=context,
            )
        assert token.consumed_at is not None
        assert dispatcher.idempotency_store._entries[key].status == "unknown"

        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=fresh_token,
                security_context=context,
            )
        assert fresh_token.consumed_at is None
        assert calls == ["x"]

        replay = await dispatcher.dispatch(
            "writer",
            {"value": "y"},
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
        assert "LA-APPROVAL" in replay
        assert "consumed" in replay
        assert calls == ["x"]

        fresh_token.verify(
            "writer",
            params,
            context,
            tool_name="writer",
            tool_version=DEFAULT_TOOL_VERSION,
            idempotency_key=fresh_token.idempotency_key,
        )
        assert fresh_token.consumed_at is not None

        await dispatcher.reconcile(
            "writer", params, session_id="s1", status="completed", result="manual"
        )
        assert (
            await dispatcher.dispatch(
                "writer", params, session_id="s1", security_context=context
            )
            == "manual"
        )
        assert calls == ["x"]

    asyncio.run(scenario())


def test_consumed_then_crash_unknown_does_not_rerun_and_token_unusable():
    calls = []

    class Crash(BaseException):
        pass

    async def crash_tool(value):
        calls.append(value)
        raise Crash("worker died after side effect")

    attach_tool_info(crash_tool, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_context()
    dispatcher, _ = make_dispatcher(crash_tool)
    params = {"value": "x"}
    token = issue_token(service, "writer", params, context)
    fresh_token = issue_token(service, "writer", params, context)
    key = dispatcher._build_idempotency_key("writer", params, "s1")

    async def scenario():
        with pytest.raises(Crash):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=token,
                security_context=context,
            )
        assert token.consumed_at is not None
        assert dispatcher.idempotency_store._entries[key].status == "unknown"

        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "writer",
                params,
                session_id="s1",
                approval_token=fresh_token,
                security_context=context,
            )
        assert fresh_token.consumed_at is None
        assert calls == ["x"]

        replay = await dispatcher.dispatch(
            "writer",
            {"value": "y"},
            session_id="s1",
            approval_token=token,
            security_context=context,
        )
        assert "LA-APPROVAL" in replay
        assert "consumed" in replay
        assert calls == ["x"]

    asyncio.run(scenario())