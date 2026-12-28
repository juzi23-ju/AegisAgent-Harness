"""Tests for H2 dispatcher-side idempotency."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from aegis_agent import AegisAgent
from aegis_agent.idempotency import (
    IdempotencyUnknownError,
    InMemoryIdempotencyStore,
)
from aegis_agent.tools import AsyncToolDispatcher


def _read_only(tool):
    """Annotate a side-effect-free test tool for the H3 side-effect boundary."""
    info = dict(getattr(tool, "tool_info", {}))
    info.setdefault("tool_name", tool.__name__)
    info.setdefault("tool_description", "Side-effect-free test tool.")
    info.setdefault("tool_params", [])
    info["side_effect"] = "read_only"
    tool.tool_info = info
    return tool


class _ToolCallCompletions:
    """One forced tool call followed by a final text answer."""

    def __init__(self, tool_name, arguments):
        self.tool_name = tool_name
        self.arguments = arguments
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            tool_call = SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(
                    name=self.tool_name,
                    arguments=json.dumps(self.arguments),
                ),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))]
        )


def test_sequential_duplicate_executes_once_and_returns_same_result():
    calls = []

    @_read_only
    async def add(a, b):
        calls.append((a, b))
        return {"sum": a + b}

    dispatcher = AsyncToolDispatcher({"add": add})

    async def scenario():
        first = await dispatcher.dispatch("add", {"a": 1, "b": 2})
        second = await dispatcher.dispatch("add", {"a": 1, "b": 2})
        return first, second

    first, second = asyncio.run(scenario())

    assert first == second == '{"sum": 3}'
    assert calls == [(1, 2)]


def test_concurrent_same_key_executes_once():
    calls = []

    @_read_only
    async def slow(value):
        calls.append(value)
        await asyncio.sleep(0.05)
        return f"result-{value}"

    dispatcher = AsyncToolDispatcher({"slow": slow})

    async def scenario():
        return await asyncio.gather(
            *[dispatcher.dispatch("slow", {"value": 7}, session_id="s1") for _ in range(5)]
        )

    results = asyncio.run(scenario())

    assert results == ["result-7"] * 5
    assert calls == [7]


def test_dict_key_order_hits_same_key():
    calls = []

    @_read_only
    async def echo(**kwargs):
        calls.append(kwargs)
        return "ok"

    dispatcher = AsyncToolDispatcher({"echo": echo})

    async def scenario():
        first = await dispatcher.dispatch("echo", {"a": 1, "b": {"x": 1, "y": 2}})
        second = await dispatcher.dispatch("echo", {"b": {"y": 2, "x": 1}, "a": 1})
        return first, second

    first, second = asyncio.run(scenario())

    assert first == second == "ok"
    assert len(calls) == 1


def test_list_order_change_does_not_hit_same_key():
    calls = []

    @_read_only
    async def sum_list(items):
        calls.append(list(items))
        return sum(items)

    dispatcher = AsyncToolDispatcher({"sum_list": sum_list})

    async def scenario():
        return await asyncio.gather(
            dispatcher.dispatch("sum_list", {"items": [1, 2, 3]}),
            dispatcher.dispatch("sum_list", {"items": [3, 2, 1]}),
        )

    asyncio.run(scenario())

    assert len(calls) == 2


def test_different_session_ids_do_not_share_results():
    calls = []

    @_read_only
    async def whoami():
        calls.append("run")
        return f"run-{len(calls)}"

    dispatcher = AsyncToolDispatcher({"whoami": whoami})

    async def scenario():
        a1 = await dispatcher.dispatch("whoami", {}, session_id="session-a")
        a2 = await dispatcher.dispatch("whoami", {}, session_id="session-a")
        b1 = await dispatcher.dispatch("whoami", {}, session_id="session-b")
        return a1, a2, b1

    a1, a2, b1 = asyncio.run(scenario())

    assert a1 == a2 == "run-1"
    assert b1 == "run-2"
    assert len(calls) == 2


def test_terminal_tool_error_is_cached_and_not_retried():
    calls = []

    @_read_only
    async def failing():
        calls.append("run")
        raise ValueError("boom")

    dispatcher = AsyncToolDispatcher({"failing": failing})

    async def scenario():
        first = await dispatcher.dispatch("failing", {})
        second = await dispatcher.dispatch("failing", {})
        return first, second

    first, second = asyncio.run(scenario())

    assert first == second
    assert "ValueError" in first
    assert "boom" not in first
    assert "Traceback" not in first
    assert calls == ["run"]


def test_type_distinction_between_bool_and_int():
    calls = []

    @_read_only
    async def echo(value):
        calls.append(value)
        return "ok"

    dispatcher = AsyncToolDispatcher({"echo": echo})

    async def scenario():
        await dispatcher.dispatch("echo", {"value": True})
        await dispatcher.dispatch("echo", {"value": 1})

    asyncio.run(scenario())

    assert calls == [True, 1]


def test_uncanonicalizable_params_rejected_without_execution():
    calls = []

    @_read_only
    async def takes_data(**kwargs):
        calls.append(kwargs)
        return "ok"

    dispatcher = AsyncToolDispatcher({"takes_data": takes_data})

    async def scenario():
        return await dispatcher.dispatch("takes_data", {"payload": {1: "bad-key"}})

    result = asyncio.run(scenario())

    assert "Idempotency key canonicalization failed" in result
    assert calls == []


def test_different_tool_names_do_not_share_cache():
    calls = []

    @_read_only
    async def first():
        calls.append("first")
        return "one"

    @_read_only
    async def second():
        calls.append("second")
        return "two"

    dispatcher = AsyncToolDispatcher({"first": first, "second": second})

    async def scenario():
        return await asyncio.gather(
            dispatcher.dispatch("first", {}, session_id="s"),
            dispatcher.dispatch("second", {}, session_id="s"),
        )

    assert asyncio.run(scenario()) == ["one", "two"]
    assert calls == ["first", "second"]


def test_idempotency_version_separates_cache_entries():
    calls = []

    @_read_only
    def produce():
        calls.append(1)
        return f"r{len(calls)}"

    shared_store = InMemoryIdempotencyStore()
    v1 = AsyncToolDispatcher(
        {"produce": produce},
        idempotency_store=shared_store,
        idempotency_version="v1",
    )
    v2 = AsyncToolDispatcher(
        {"produce": produce},
        idempotency_store=shared_store,
        idempotency_version="v2",
    )

    async def scenario():
        return (
            await v1.dispatch("produce", {}, session_id="s"),
            await v1.dispatch("produce", {}, session_id="s"),
            await v2.dispatch("produce", {}, session_id="s"),
        )

    assert asyncio.run(scenario()) == ("r1", "r1", "r2")
    assert calls == [1, 1]


def test_cancellation_releases_reservation_for_next_call():
    calls = []

    async def scenario():
        started = asyncio.Event()
        proceed = asyncio.Event()

        @_read_only
        async def slow():
            calls.append("slow")
            started.set()
            await proceed.wait()
            return "late"

        dispatcher = AsyncToolDispatcher({"slow": slow})
        task = asyncio.create_task(dispatcher.dispatch("slow", {}, session_id="s"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        @_read_only
        async def quick():
            calls.append("quick")
            return "fresh"

        dispatcher.function_mappings["slow"] = quick
        assert await dispatcher.dispatch("slow", {}, session_id="s") == "fresh"
        return calls

    assert asyncio.run(scenario()) == ["slow", "quick"]


def test_aegis_agent_scopes_tool_idempotency_by_session():
    calls = []

    def counter():
        calls.append(1)
        return f"run-{len(calls)}"

    counter.tool_info = {
        "tool_name": "counter",
        "tool_description": "Count invocations.",
        "tool_params": [],
        "side_effect": "read_only",
    }

    agent = AegisAgent(
        model="test-model",
        api_key="test-key",
        auto_discover_skills=False,
        tools=[counter],
    )

    for session_id in ("session-a", "session-a", "session-b", "session-b"):
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=_ToolCallCompletions("counter", {}))
        )
        assert agent.run("go", session_id=session_id) == "done"

    assert len(calls) == 2


def test_aegis_agent_runtime_tools_keep_session_idempotency_store():
    calls = []

    def tick():
        calls.append(1)
        return f"run-{len(calls)}"

    tick.tool_info = {
        "tool_name": "tick",
        "tool_description": "Count invocations.",
        "tool_params": [],
        "side_effect": "read_only",
    }

    agent = AegisAgent(
        model="test-model",
        api_key="test-key",
        auto_discover_skills=False,
    )

    for session_id in ("session-a", "session-a", "session-b", "session-b"):
        agent.client = SimpleNamespace(
            chat=SimpleNamespace(completions=_ToolCallCompletions("tick", {}))
        )
        assert agent.run("go", tools=[tick], session_id=session_id) == "done"

    assert len(calls) == 2


def test_timeout_records_unknown_without_rerun_and_reconciles_completed():
    calls = []

    @_read_only
    async def slow(value):
        calls.append(value)
        await asyncio.sleep(1)
        return f"late-{value}"

    store = InMemoryIdempotencyStore()
    dispatcher = AsyncToolDispatcher({"slow": slow}, idempotency_store=store)

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch(
                "slow", {"value": 1}, session_id="s1", timeout=0.02
            )
        # Same key again: no rerun, explicit unknown/reconciliation error.
        with pytest.raises(IdempotencyUnknownError) as info:
            await dispatcher.dispatch("slow", {"value": 1}, session_id="s1")
        assert "unknown" in str(info.value).lower()
        assert "reconcil" in str(info.value).lower()
        assert calls == [1]

        await dispatcher.reconcile(
            "slow",
            {"value": 1},
            session_id="s1",
            status="completed",
            result="manual-result",
        )
        assert (
            await dispatcher.dispatch("slow", {"value": 1}, session_id="s1")
            == "manual-result"
        )
        assert calls == [1]

    asyncio.run(scenario())


def test_unknown_reconciled_failed_returns_failure_without_rerun():
    calls = []

    @_read_only
    async def timing_out(value):
        calls.append(value)
        raise TimeoutError("inner deadline")

    dispatcher = AsyncToolDispatcher({"work": timing_out})

    async def scenario():
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch("work", {"value": 2})
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch("work", {"value": 2})
        assert calls == [2]

        await dispatcher.reconcile(
            "work",
            {"value": 2},
            status="failed",
            error=ValueError("verified failure"),
        )
        with pytest.raises(ValueError, match="verified failure"):
            await dispatcher.dispatch("work", {"value": 2})
        assert calls == [2]

    asyncio.run(scenario())


def test_crash_like_interruption_records_unknown_without_rerun():
    calls = []

    class Crash(BaseException):
        pass

    @_read_only
    async def crash_tool():
        calls.append("crash")
        raise Crash("worker died")

    dispatcher = AsyncToolDispatcher({"crash": crash_tool})

    async def scenario():
        with pytest.raises(Crash):
            await dispatcher.dispatch("crash", {}, session_id="s")
        with pytest.raises(IdempotencyUnknownError):
            await dispatcher.dispatch("crash", {}, session_id="s")
        assert calls == ["crash"]

        await dispatcher.reconcile(
            "crash", {}, session_id="s", status="completed", result="ok"
        )
        assert await dispatcher.dispatch("crash", {}, session_id="s") == "ok"
        assert calls == ["crash"]

    asyncio.run(scenario())
