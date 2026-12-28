"""H4 stage-2 retry integration tests for tool dispatcher and provider adapter.

All provider and tool behavior is driven by fakes; no real network request is
made and injected sleep functions never wait.
"""

import asyncio
from types import SimpleNamespace

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.litellm_client import LiteLLMClient
from aegis_agent.persistent.retries import BackendFailure, RetryPolicy
from aegis_agent.security import ApprovalService, ApprovalToken, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)

TINY_DELAY = 0.001


def tiny_policy(max_retries=2):
    return RetryPolicy(
        max_retries=max_retries,
        base_delay=TINY_DELAY,
        max_delay=TINY_DELAY,
        jitter=0,
        full_jitter=False,
    )


class RecordingSleep:
    def __init__(self):
        self.sleeps = []

    def __call__(self, seconds):
        self.sleeps.append(seconds)


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


class AdvanceSleep:
    def __init__(self, clock):
        self.clock = clock
        self.sleeps = []

    def __call__(self, seconds):
        self.sleeps.append(seconds)
        self.clock.now += seconds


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


def make_dispatcher(tools, *, service=None, ledger=None, policy=None, sleep=None,
                    clock=None):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    kwargs = {}
    if service is not None:
        kwargs["approval_verifier"] = service.verifier()
    if ledger is not None:
        kwargs["ledger"] = ledger
    if policy is not None:
        kwargs["retry_policy"] = policy
    if sleep is not None:
        kwargs["retry_sleep"] = sleep
    if clock is not None:
        kwargs["retry_clock"] = clock
    return AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tool dispatcher retry integration
# ---------------------------------------------------------------------------


def test_read_only_transient_failure_retries_and_succeeds():
    calls = []

    async def reader(value="x"):
        calls.append(value)
        if len(calls) == 1:
            raise ConnectionError("connection reset before response")
        return "ok"

    attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    sleeps = RecordingSleep()
    dispatcher = make_dispatcher(
        [reader], policy=tiny_policy(), sleep=sleeps
    )

    result = asyncio.run(
        dispatcher.dispatch("reader", {"value": "x"}, session_id="s1")
    )

    assert result == "ok"
    assert calls == ["x", "x"]
    assert len(sleeps.sleeps) == 1
    assert sleeps.sleeps[0] == pytest.approx(TINY_DELAY)


def test_dispatcher_without_retry_policy_keeps_single_attempt_semantics():
    calls = []

    def reader(value="x"):
        calls.append(value)
        raise ConnectionError("down")

    attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    dispatcher = make_dispatcher([reader])

    result = asyncio.run(dispatcher.dispatch("reader", {"value": "x"}))

    assert calls == ["x"]
    assert isinstance(result, str)
    assert "[LA-TOOL]" in result


def test_write_tool_timeout_is_not_retried_and_enters_unknown():
    calls = []

    def writer(value="x"):
        calls.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = FakeLedger()
    sleeps = RecordingSleep()
    dispatcher = make_dispatcher(
        [writer], service=service, ledger=ledger,
        policy=tiny_policy(), sleep=sleeps,
    )
    params = {"value": "x"}
    token = service.issue_for_tool(
        "writer", params, context, session_id="s1"
    )

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id="s1",
                approval_token=token, security_context=context,
            )
        )

    assert calls == ["x"]  # timeout is not auto-retried
    assert sleeps.sleeps == []
    assert ledger.settled == [] and ledger.released == []
    assert len(ledger.frozen) == 1
    assert token.consumed_at is not None

    # The unknown key is terminal for automatic execution: still no rerun.
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id="s1",
                approval_token=token, security_context=context,
            )
        )
    assert calls == ["x"]


def test_write_tool_transient_failure_goes_unknown_without_retry():
    calls = []

    def writer(value="x"):
        calls.append(value)
        raise ConnectionError("reset after write may have happened")

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = FakeLedger()
    sleeps = RecordingSleep()
    dispatcher = make_dispatcher(
        [writer], service=service, ledger=ledger,
        policy=tiny_policy(), sleep=sleeps,
    )
    params = {"value": "x"}
    token = service.issue_for_tool(
        "writer", params, context, session_id="s1"
    )

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id="s1",
                approval_token=token, security_context=context,
            )
        )

    assert calls == ["x"]  # side-effecting tool never auto-retries
    assert sleeps.sleeps == []
    assert ledger.settled == [] and ledger.released == []
    assert len(ledger.frozen) == 1


def _retrying_write_scenario():
    calls = []
    failures = [
        BackendFailure(
            "request not dispatched", category="transient",
            retryable=True, safe_to_retry=True,
        )
    ]

    def writer(value="x"):
        calls.append(value)
        if failures:
            raise failures.pop()
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = FakeLedger()
    sleeps = RecordingSleep()
    dispatcher = make_dispatcher(
        [writer], service=service, ledger=ledger,
        policy=tiny_policy(), sleep=sleeps,
    )
    params = {"value": "x"}
    token = service.issue_for_tool(
        "writer", params, context, session_id="s1"
    )
    return {
        "calls": calls,
        "service": service,
        "context": context,
        "ledger": ledger,
        "sleeps": sleeps,
        "dispatcher": dispatcher,
        "params": params,
        "token": token,
    }


def test_approval_token_consumed_once_across_tool_retries(monkeypatch):
    scenario = _retrying_write_scenario()
    token = scenario["token"]
    consume_calls = []
    original_verify = ApprovalToken.verify

    def spy_verify(self, *args, **kwargs):
        if kwargs.get("consume", True):
            consume_calls.append(self.token_id)
        return original_verify(self, *args, **kwargs)

    monkeypatch.setattr(ApprovalToken, "verify", spy_verify)

    result = asyncio.run(
        scenario["dispatcher"].dispatch(
            "writer", scenario["params"], session_id="s1",
            approval_token=token, security_context=scenario["context"],
        )
    )

    assert result == "written"
    assert scenario["calls"] == ["x", "x"]
    assert consume_calls == [token.token_id]
    assert token.consumed_at is not None
    assert len(scenario["sleeps"].sleeps) == 1


def test_ledger_settles_once_across_tool_retries():
    scenario = _retrying_write_scenario()
    ledger = scenario["ledger"]
    dispatcher = scenario["dispatcher"]
    params = scenario["params"]

    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id="s1",
            approval_token=scenario["token"],
            security_context=scenario["context"],
        )
    )

    assert result == "written"
    assert scenario["calls"] == ["x", "x"]
    key = dispatcher._build_idempotency_key("writer", params, "s1")
    assert ledger.reserved == [key]
    assert ledger.settled == [key]
    assert ledger.released == []
    assert ledger.frozen == []


def test_dispatcher_retry_deadline_stops_retries():
    calls = []

    def reader(value="x"):
        calls.append(value)
        raise ConnectionError("still down")

    attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    clock = FakeClock()
    sleep = AdvanceSleep(clock)
    policy = RetryPolicy(
        max_retries=5, base_delay=1, max_delay=10, jitter=0,
        full_jitter=False,
    )
    dispatcher = make_dispatcher(
        [reader], policy=policy, clock=clock, sleep=sleep
    )

    result = asyncio.run(
        dispatcher.dispatch(
            "reader", {"value": "x"}, session_id="s1", retry_deadline=2.5
        )
    )

    # Attempt 1 at t=0 sleeps 1s; attempt 2 at t=1 would sleep 2s and cross
    # the deadline at 2.5, so no third attempt is made.
    assert calls == ["x", "x"]
    assert sleep.sleeps == [1.0]
    assert clock.now == 1.0
    assert isinstance(result, str)
    assert "[LA-TOOL]" in result


# ---------------------------------------------------------------------------
# Provider (LiteLLM adapter) retry integration
# ---------------------------------------------------------------------------


class FakeStatusError(Exception):
    def __init__(self, status_code, message="provider error"):
        super().__init__(message)
        self.status_code = status_code


class FakeAPIConnectionError(Exception):
    pass


class ScriptedLiteLLM:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = []

    def completion(self, **params):
        self.calls.append(params)
        if not self._outcomes:
            raise AssertionError("unexpected completion call")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_stream(*chunks, error=None):
    def generator():
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    return generator()


def test_provider_without_retry_policy_keeps_legacy_single_attempt():
    error = FakeStatusError(429)
    fake = ScriptedLiteLLM([error])
    client = LiteLLMClient(litellm_module=fake)

    with pytest.raises(FakeStatusError) as info:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "ping"}]
        )

    assert info.value is error
    assert len(fake.calls) == 1
    assert "num_retries" not in fake.calls[0]
    assert fake.calls[0]["drop_params"] is True


def test_provider_429_retry_succeeds():
    fake = ScriptedLiteLLM([
        FakeStatusError(429),
        SimpleNamespace(choices=["ok"]),
    ])
    sleeps = RecordingSleep()
    client = LiteLLMClient(
        api_key="provider-key",
        base_url="https://provider.example/v1",
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_sleep=sleeps,
    )

    response = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "ping"}]
    )

    assert response.choices == ["ok"]
    assert len(fake.calls) == 2
    # Adapter retries are active, so hidden SDK retries are forced off.
    assert all(call["num_retries"] == 0 for call in fake.calls)
    assert all(call["api_key"] == "provider-key" for call in fake.calls)
    assert len(sleeps.sleeps) == 1
    assert sleeps.sleeps[0] == pytest.approx(TINY_DELAY)


@pytest.mark.parametrize(
    "error",
    [
        FakeStatusError(500),
        FakeStatusError(502),
        FakeStatusError(503),
        FakeStatusError(504),
        ConnectionError("reset"),
        FakeAPIConnectionError("connection refused"),
    ],
    ids=["500", "502", "503", "504", "connection", "sdk-connection"],
)
def test_provider_transient_failures_before_response_are_retried(error):
    fake = ScriptedLiteLLM([error, SimpleNamespace(choices=["ok"])])
    sleeps = RecordingSleep()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_sleep=sleeps,
    )

    response = client.chat.completions.create(model="m", messages=[])

    assert response.choices == ["ok"]
    assert len(fake.calls) == 2
    assert len(sleeps.sleeps) == 1


def test_provider_non_retryable_status_is_not_retried():
    error = FakeStatusError(401)
    fake = ScriptedLiteLLM([error])
    sleeps = RecordingSleep()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_sleep=sleeps,
    )

    with pytest.raises(FakeStatusError) as info:
        client.chat.completions.create(model="m", messages=[])

    assert info.value is error
    assert len(fake.calls) == 1
    assert sleeps.sleeps == []


def test_provider_stream_interrupted_after_delivery_is_not_retried():
    chunk = SimpleNamespace(id="chunk-1")
    error = ConnectionError("stream dropped")
    fake = ScriptedLiteLLM([make_stream(chunk, error=error)])
    sleeps = RecordingSleep()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_sleep=sleeps,
    )

    stream = client.chat.completions.create(
        model="m", messages=[], stream=True
    )
    received = []
    with pytest.raises(ConnectionError) as info:
        for item in stream:
            received.append(item)

    assert info.value is error
    assert received == [chunk]
    assert len(fake.calls) == 1
    assert sleeps.sleeps == []


def test_provider_stream_failure_before_first_chunk_is_retried():
    chunk = SimpleNamespace(id="chunk-1")
    fake = ScriptedLiteLLM([
        FakeStatusError(503),
        make_stream(chunk),
    ])
    sleeps = RecordingSleep()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_sleep=sleeps,
    )

    stream = client.chat.completions.create(
        model="m", messages=[], stream=True
    )
    chunks = list(stream)

    assert chunks == [chunk]
    assert len(fake.calls) == 2
    assert all(call["num_retries"] == 0 for call in fake.calls)
    assert len(sleeps.sleeps) == 1


def test_provider_retry_deadline_stops_retries():
    clock = FakeClock()
    sleep = AdvanceSleep(clock)
    policy = RetryPolicy(
        max_retries=5, base_delay=1, max_delay=10, jitter=0,
        full_jitter=False,
    )
    error = FakeStatusError(503)
    fake = ScriptedLiteLLM([FakeStatusError(503) for _ in range(4)])
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=policy,
        retry_clock=clock,
        retry_sleep=sleep,
        retry_deadline=2.5,
    )

    with pytest.raises(FakeStatusError) as info:
        client.chat.completions.create(model="m", messages=[])

    assert type(info.value) is FakeStatusError
    assert len(fake.calls) == 2
    assert sleep.sleeps == [1.0]
    assert clock.now == 1.0