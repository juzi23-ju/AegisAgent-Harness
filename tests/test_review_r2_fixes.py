"""R2 review fix tests: dispatcher without retry policy and syncgen timeout."""

import asyncio

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)


class FakeLedger:
    def __init__(self):
        self.reserved = []
        self.settled = []
        self.released = []
        self.frozen = []
        self.records = {}

    def get(self, key):
        return self.records.get(key)

    def reserve(self, key):
        self.reserved.append(key)
        self.records[key] = {"status": "reserved"}
        return self.records[key]

    def settle(self, key):
        self.settled.append(key)
        self.records[key] = {"status": "settled"}
        return self.records[key]

    def release(self, key):
        self.released.append(key)
        self.records[key] = {"status": "released"}
        return self.records[key]

    def freeze(self, key, *, reason=None):
        self.frozen.append((key, reason))
        self.records[key] = {"status": "frozen", "reason": reason}
        return self.records[key]


def attach_tool_info(func, name, *, side_effect):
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


def make_security_context(*, allowed=("tool.writer",)):
    return SecurityContext(
        user_id="alice",
        tenant_id="tenant-a",
        project_id="project-a",
        run_id="run-a",
        policy_version="policy-1",
        permissions=PermissionSet(
            allowed=frozenset(allowed), max_risk=CapabilityRisk.DESTRUCTIVE
        ),
        resources=frozenset(),
        network_allowed=False,
        sandbox_required=False,
    )


def make_dispatcher(tools, *, service=None, ledger=None):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    kwargs = {}
    if service is not None:
        kwargs["approval_verifier"] = service.verifier()
    if ledger is not None:
        kwargs["ledger"] = ledger
    return AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        **kwargs,
    )


def _write_scenario(exc):
    calls = []

    def writer(value="x"):
        calls.append(value)
        raise exc

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = FakeLedger()
    dispatcher = make_dispatcher([writer], service=service, ledger=ledger)
    params = {"value": "x"}
    token = service.issue_for_tool(
        "writer", params, context, session_id="s1"
    )
    return calls, context, ledger, dispatcher, params, token


def test_write_tool_without_retry_policy_connection_error_goes_unknown():
    calls, context, ledger, dispatcher, params, token = _write_scenario(
        ConnectionError("reset after write may have happened")
    )

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id="s1",
                approval_token=token, security_context=context,
            )
        )

    assert calls == ["x"]
    assert ledger.settled == [] and ledger.released == []
    assert len(ledger.frozen) == 1
    assert token.consumed_at is not None

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id="s1",
                approval_token=token, security_context=context,
            )
        )
    assert calls == ["x"]


def test_write_tool_without_retry_policy_value_error_releases_ledger():
    calls, context, ledger, dispatcher, params, token = _write_scenario(
        ValueError("bad input")
    )

    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id="s1",
            approval_token=token, security_context=context,
        )
    )

    assert calls == ["x"]
    assert isinstance(result, str)
    assert "[LA-TOOL]" in result
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    assert ledger.reserved == [key]
    assert ledger.released == [key]
    assert ledger.frozen == []
    assert ledger.settled == []


def test_syncgen_read_only_tool_timeout_rejected_without_running_body():
    flags = []

    def gen_tool():
        flags.append("entered")
        yield "a"
        yield "b"

    attach_tool_info(gen_tool, "gen_tool", side_effect=SIDE_EFFECT_READ_ONLY)
    dispatcher = make_dispatcher([gen_tool])

    result = asyncio.run(dispatcher.dispatch("gen_tool", {}, timeout=0.1))

    assert isinstance(result, str)
    assert "[LA-TOOL]" in result
    assert flags == []

    generator = asyncio.run(dispatcher.dispatch("gen_tool", {}))
    assert list(generator) == ["a", "b"]
    assert flags == ["entered"]