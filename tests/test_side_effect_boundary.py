"""Tests for H3 phase 1 side-effect metadata and execution boundary."""

import asyncio

import pytest

from aegis_agent.capabilities import (
    BaseCapabilityProvider,
    CapabilityRegistry,
    CapabilityRisk,
    CapabilitySpec,
    PermissionSet,
)
from aegis_agent.idempotency import InMemoryIdempotencyStore
from aegis_agent.security import ApprovalToken, CapabilityGate, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_EXTERNAL,
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_UNKNOWN,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
    get_tool_side_effect,
)

_MISSING = object()


def make_tool(name, *, side_effect=_MISSING, calls=None, result="ok"):
    def tool(value: str = "default"):
        if calls is not None:
            calls.append(value)
        return result

    tool.tool_info = {
        "tool_name": name,
        "tool_description": f"test tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "test value",
                "type": "string",
                "required": False,
            },
        ],
    }
    if side_effect is not _MISSING:
        tool.tool_info["side_effect"] = side_effect
    return tool


def make_registry_dispatcher(tool, *, store=None, dispatcher_cls=AsyncToolDispatcher):
    registry = ToolRegistry()
    assert registry.register_tool(tool)
    name = tool.tool_info["tool_name"]
    dispatcher = dispatcher_cls(
        registry.function_mappings,
        registry.function_info,
        idempotency_store=store,
    )
    return dispatcher, registry, name


class _ReservedApprovalDispatcher(AsyncToolDispatcher):
    """Simulates the phase-2 approval extension point without implementing tokens."""

    async def _authorize_side_effect(
        self,
        tool_name,
        side_effect,
        tool_params,
        *,
        security_context=None,
        approval_token=None,
        capability_gate=None,
    ):
        if approval_token == "phase2-approved":
            return None
        return await super()._authorize_side_effect(
            tool_name,
            side_effect,
            tool_params,
            security_context=security_context,
            approval_token=approval_token,
            capability_gate=capability_gate,
        )


def _restricted_context(allowed):
    return SecurityContext(
        user_id="alice",
        tenant_id="tenant-a",
        project_id="project-a",
        run_id="run-a",
        permissions=PermissionSet(allowed=frozenset(allowed)),
        resources=frozenset(),
        network_allowed=False,
        sandbox_required=False,
        policy_version="policy-1",
    )


def test_read_only_tool_is_allowed():
    calls = []
    tool = make_tool("reader", side_effect=SIDE_EFFECT_READ_ONLY, calls=calls)
    dispatcher, _, name = make_registry_dispatcher(tool)

    result = asyncio.run(dispatcher.dispatch(name, {"value": "hello"}))

    assert result == "ok"
    assert calls == ["hello"]


def test_unannotated_tool_defaults_to_unknown_and_is_blocked():
    calls = []
    tool = make_tool("unannotated", calls=calls)
    dispatcher, registry, name = make_registry_dispatcher(tool)

    assert registry.function_info[name]["side_effect"] == SIDE_EFFECT_UNKNOWN
    assert get_tool_side_effect(tool.tool_info) == SIDE_EFFECT_UNKNOWN

    result = asyncio.run(dispatcher.dispatch(name, {"value": "x"}))

    assert "LA-APPROVAL" in result
    assert "requires approval" in result
    assert SIDE_EFFECT_UNKNOWN in result
    assert calls == []

    # A raw mapping without function_info/annotation is unknown as well.
    raw_dispatcher = AsyncToolDispatcher({name: tool})
    raw_result = asyncio.run(raw_dispatcher.dispatch(name, {"value": "x"}))
    assert "LA-APPROVAL" in raw_result
    assert calls == []


@pytest.mark.parametrize(
    "side_effect",
    [SIDE_EFFECT_WRITE, SIDE_EFFECT_EXTERNAL, SIDE_EFFECT_UNKNOWN],
)
def test_non_read_only_tool_is_blocked_without_approval(side_effect):
    calls = []
    tool = make_tool(f"{side_effect}_tool", side_effect=side_effect, calls=calls)
    store = InMemoryIdempotencyStore()
    dispatcher, _, name = make_registry_dispatcher(tool, store=store)

    result = asyncio.run(
        dispatcher.dispatch(name, {"value": "x"}, session_id="session-a")
    )

    assert "LA-APPROVAL" in result
    assert "requires approval" in result
    assert side_effect in result
    assert calls == []
    key = dispatcher._build_idempotency_key(name, {"value": "x"}, "session-a")
    assert key not in store._entries


def test_capability_gate_permission_checked_before_approval():
    invoked = []

    class Writer(BaseCapabilityProvider):
        name = "writer"
        version = "1"

        def __init__(self):
            super().__init__([
                CapabilitySpec(
                    "tool.write",
                    risk=CapabilityRisk.SENSITIVE,
                    write=True,
                    requires_approval=True,
                )
            ])

        async def invoke(self, capability, **arguments):
            invoked.append(arguments)
            return arguments

    registry = CapabilityRegistry()
    registry.register(Writer())
    gate = CapabilityGate(registry)
    context = _restricted_context({"tool.read"})
    token = ApprovalToken.issue("tool.write", {"value": "x"}, context)

    with pytest.raises(PermissionError, match="denied"):
        asyncio.run(
            gate.invoke(
                "tool.write",
                {"value": "x"},
                context,
                approval_token=token,
            )
        )

    assert invoked == []
    assert token.consumed_at is None


def test_dispatcher_permission_denial_beats_reserved_approval():
    calls = []
    tool = make_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    store = InMemoryIdempotencyStore()
    dispatcher, _, name = make_registry_dispatcher(
        tool,
        store=store,
        dispatcher_cls=_ReservedApprovalDispatcher,
    )
    context = _restricted_context({"tool.read"})

    result = asyncio.run(
        dispatcher.dispatch(
            name,
            {"value": "x"},
            session_id="session-a",
            approval_token="phase2-approved",
            security_context=context,
        )
    )

    assert "LA-POLICY" in result
    assert calls == []
    key = dispatcher._build_idempotency_key(name, {"value": "x"}, "session-a")
    assert key not in store._entries


def test_blocked_key_is_not_polluted_and_approval_path_can_complete():
    calls = []
    tool = make_tool("writer", side_effect=SIDE_EFFECT_WRITE, calls=calls)
    store = InMemoryIdempotencyStore()
    dispatcher, _, name = make_registry_dispatcher(
        tool,
        store=store,
        dispatcher_cls=_ReservedApprovalDispatcher,
    )
    key = dispatcher._build_idempotency_key(name, {"value": "x"}, "session-a")

    blocked = asyncio.run(
        dispatcher.dispatch(name, {"value": "x"}, session_id="session-a")
    )

    assert "LA-APPROVAL" in blocked
    assert calls == []
    # Blocked before idempotency reservation: no pending or terminal error.
    assert key not in store._entries

    approved = asyncio.run(
        dispatcher.dispatch(
            name,
            {"value": "x"},
            session_id="session-a",
            approval_token="phase2-approved",
        )
    )

    assert approved == "ok"
    assert calls == ["x"]
    assert store._entries[key].status == "completed"

    cached = asyncio.run(
        dispatcher.dispatch(
            name,
            {"value": "x"},
            session_id="session-a",
            approval_token="phase2-approved",
        )
    )
    assert cached == "ok"
    assert calls == ["x"]


def test_side_effect_validation_and_builtin_annotations():
    from aegis_agent.builtin_tools.nos import upload_file_to_oss
    from aegis_agent.builtin_tools.python_executor import (
        execute_python_code,
        execute_python_code_stream,
        execute_python_file,
    )
    from aegis_agent.builtin_tools.safe_expression import safe_expression

    assert safe_expression.tool_info["side_effect"] == SIDE_EFFECT_READ_ONLY
    assert upload_file_to_oss.tool_info["side_effect"] == SIDE_EFFECT_EXTERNAL
    for builtin in (
        execute_python_code,
        execute_python_file,
        execute_python_code_stream,
    ):
        assert get_tool_side_effect(builtin.tool_info) == SIDE_EFFECT_UNKNOWN

    # Missing side_effect remains valid for backward compatibility.
    assert ToolRegistry.validate_tool_info({
        "tool_name": "legacy_tool",
        "tool_description": "legacy",
        "tool_params": [],
    }) == []

    diagnostics = ToolRegistry.validate_tool_info({
        "tool_name": "bad_side_effect",
        "tool_description": "invalid classification",
        "tool_params": [],
        "side_effect": "delete",
    })
    assert any(
        item["field"] == "side_effect" and item["level"] == "error"
        for item in diagnostics
    )