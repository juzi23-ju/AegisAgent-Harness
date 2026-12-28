"""H4 stage-3 fault injection acceptance tests.

All provider, tool, approval and ledger behavior is driven by in-process fakes;
no real network request is made and injected sleep/clock functions never wait.
Each scenario records counters (trials, successes, attempts, committed side
effects, duplicate side effects, automatic retries after an unknown outcome)
and the module prints a machine-readable metric summary at the end of the
pytest session (run with ``-s`` to capture it).
"""

import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.idempotency import IdempotencyUnknownError
from aegis_agent.litellm_client import LiteLLMClient
from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
from aegis_agent.persistent.ledger import (
    LEDGER_FROZEN,
    LEDGER_SETTLED,
    MinimalLedger,
)
from aegis_agent.persistent.retries import (
    BackendFailure,
    RetryPolicy,
)
from aegis_agent.persistent.store import ControlStore
from aegis_agent.security import ApprovalService, SecurityContext
from aegis_agent.tools import (
    AsyncToolDispatcher,
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)

TINY_DELAY = 0.001

SCENARIO_LABELS = {
    "provider_429_retry_after_success": "429 + Retry-After 后成功",
    "provider_connection_failure_success": "连接失败后成功",
    "provider_5xx_success": "5xx 后成功",
    "provider_auth_401_403_no_retry": "鉴权失败(401/403)不重试",
    "provider_stream_interrupted_after_delivery_no_retry": "流中断(已交付后)不透明重试",
    "retry_budget_exhausted_stops": "预算不足终止",
    "retry_deadline_exhausted_stops": "deadline 耗尽终止",
    "tool_pre_execution_failure_retry_success": "工具执行前失败重试成功",
    "write_tool_post_commit_response_lost_no_rerun": "提交后响应丢失不重跑(write unknown)",
    "concurrent_same_key_single_side_effect": "并发重复同键仅一次副作用",
    "crash_recovery_completed_first_result": "崩溃恢复:新实例返回首结果",
    "crash_recovery_unknown_no_rerun": "崩溃恢复:unknown 不重跑",
    "ledger_settle_failure_no_duplicate": "Ledger 写入失败:settle 失败不重复副作用",
    "ledger_reserve_failure_no_side_effect": "Ledger 写入失败:reserve 失败 fail-closed",
    "ledger_freeze_failure_unknown_authoritative": "Ledger 写入失败:freeze 失败仍以 unknown 为准",
    "ledger_release_failure_no_side_effect": "Ledger 写入失败:release 失败上抛错误",
    "expired_approval_not_executed": "审批过期不执行",
}

SCENARIO_ORDER = list(SCENARIO_LABELS)

RESULTS = {}


@dataclass
class ScenarioMetrics:
    scenario: str
    label: str
    trials: int
    successes: int
    attempts: list
    side_effects: int = 0
    duplicate_side_effects: int = 0
    unknown_auto_retries: int = 0
    notes: str = ""


def record_metrics(scenario, *, trials, successes, attempts, side_effects=0,
                   duplicate_side_effects=0, unknown_auto_retries=0, notes=""):
    assert scenario in SCENARIO_LABELS, scenario
    assert scenario not in RESULTS, f"metrics already recorded for {scenario}"
    assert 0 <= successes <= trials
    assert duplicate_side_effects == 0
    assert unknown_auto_retries == 0
    RESULTS[scenario] = ScenarioMetrics(
        scenario=scenario,
        label=SCENARIO_LABELS[scenario],
        trials=trials,
        successes=successes,
        attempts=list(attempts),
        side_effects=side_effects,
        duplicate_side_effects=duplicate_side_effects,
        unknown_auto_retries=unknown_auto_retries,
        notes=notes,
    )


def metrics_as_dicts():
    return [
        {
            "scenario": item.scenario,
            "label": item.label,
            "trials": item.trials,
            "successes": item.successes,
            "attempts": item.attempts,
            "side_effects": item.side_effects,
            "duplicate_side_effects": item.duplicate_side_effects,
            "unknown_auto_retries": item.unknown_auto_retries,
            "notes": item.notes,
        }
        for item in (RESULTS[name] for name in SCENARIO_ORDER if name in RESULTS)
    ]


@pytest.fixture(scope="session", autouse=True)
def _print_fault_injection_metrics():
    yield
    payload = metrics_as_dicts()
    print("\nH4_FAULT_INJECTION_METRICS_JSON=" + json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Shared fakes and helpers
# ---------------------------------------------------------------------------


def tiny_policy(max_retries=2):
    return RetryPolicy(
        max_retries=max_retries,
        base_delay=TINY_DELAY,
        max_delay=TINY_DELAY,
        jitter=0,
        full_jitter=False,
    )


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start
        self.sleeps = []

    def __call__(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeStatusError(Exception):
    def __init__(self, status_code, *, headers=None, message="provider error"):
        super().__init__(message)
        self.status_code = status_code
        if headers is not None:
            self.response = SimpleNamespace(status_code=status_code, headers=headers)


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


class FakeRetryBudget:
    def __init__(self, limit=None):
        self.limit = limit
        self.reserved = []
        self.settled = []
        self.released = []

    def reserve(self, attempt):
        self.reserved.append(attempt)
        if self.limit is not None and attempt > self.limit:
            return False
        return object()

    def settle(self, handle, success):
        self.settled.append((handle, success))

    def release(self, handle):
        self.released.append(handle)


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


class RecordingLedger:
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
        self.records[key] = {"status": "reserved", "key": key}
        return self.records[key]

    def settle(self, key):
        self.settled.append(key)
        self.records[key] = {"status": "settled", "key": key}
        return self.records[key]

    def release(self, key):
        self.released.append(key)
        self.records[key] = {"status": "released", "key": key}
        return self.records[key]

    def freeze(self, key, *, reason=None):
        self.frozen.append((key, reason))
        self.records[key] = {"status": "frozen", "key": key, "reason": reason}
        return self.records[key]


class FaultyLedger(RecordingLedger):
    """Recording ledger with injectable write failures (one-shot each)."""

    def __init__(self, *, fail_reserve=0, fail_settle=0, fail_release=0,
                 fail_freeze=0):
        super().__init__()
        self._fail_reserve = fail_reserve
        self._fail_settle = fail_settle
        self._fail_release = fail_release
        self._fail_freeze = fail_freeze
        self.reserve_attempts = []
        self.settle_attempts = []
        self.release_attempts = []
        self.freeze_attempts = []

    def reserve(self, key):
        self.reserve_attempts.append(key)
        if self._fail_reserve:
            self._fail_reserve -= 1
            raise OSError("ledger reserve write failed")
        return super().reserve(key)

    def settle(self, key):
        self.settle_attempts.append(key)
        if self._fail_settle:
            self._fail_settle -= 1
            raise OSError("ledger settle write failed")
        return super().settle(key)

    def release(self, key):
        self.release_attempts.append(key)
        if self._fail_release:
            self._fail_release -= 1
            raise OSError("ledger release write failed")
        return super().release(key)

    def freeze(self, key, *, reason=None):
        self.freeze_attempts.append((key, reason))
        if self._fail_freeze:
            self._fail_freeze -= 1
            raise OSError("ledger freeze write failed")
        return super().freeze(key, reason=reason)


def make_dispatcher(tools, *, service=None, ledger=None, policy=None,
                    clock=None, sleep=None, idempotency_store=None):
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
    if idempotency_store is not None:
        kwargs["idempotency_store"] = idempotency_store
    if clock is not None:
        kwargs["retry_clock"] = clock
    if sleep is not None:
        kwargs["retry_sleep"] = sleep
    return AsyncToolDispatcher(
        registry.function_mappings, registry.function_info, **kwargs
    )


# ---------------------------------------------------------------------------
# Durable ControlStore fixture (for crash/restart scenarios only)
# ---------------------------------------------------------------------------


@contextmanager
def _windows_private_dir_bridge(root: Path):
    if os.name != "nt":
        yield
        return
    target = os.path.normcase(os.path.abspath(str(Path(root).expanduser().resolve())))
    real_stat = Path.stat

    def stat_with_private_mode(self, *args, **kwargs):
        info = real_stat(self, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(self))) == target:
            return os.stat_result((0o40700,) + tuple(info)[1:])
        return info

    Path.stat = stat_with_private_mode
    try:
        yield
    finally:
        Path.stat = real_stat


def _writable_temp_base() -> Path:
    candidates = [
        Path(tempfile.gettempdir()),
        Path(__file__).resolve().parents[1] / "data",
    ]
    for base in candidates:
        probe = base / ("aegis-agent-fault-tmp-probe-" + uuid4().hex)
        try:
            os.makedirs(probe)
            (probe / "write.tmp").write_bytes(b"ok")
            return base
        except OSError:
            continue
        finally:
            shutil.rmtree(probe, ignore_errors=True)
    raise RuntimeError("no writable temporary directory available for tests")


@pytest.fixture
def new_control_store():
    """Return a factory creating distinct ControlStore instances on one root."""
    base = _writable_temp_base()
    root = base / ("aegis-agent-fault-injection-" + uuid4().hex)
    os.makedirs(root)
    if os.name != "nt":
        os.chmod(root, 0o700)
    else:
        db = sqlite3.connect(str(root / "control.sqlite3"))
        try:
            db.execute("PRAGMA journal_mode=WAL")
        finally:
            db.close()
        from aegis_agent.storage_identity import ensure_database_identity
        ensure_database_identity(root / 'control.sqlite3', adopt_legacy=True)

    def make():
        with _windows_private_dir_bridge(root):
            return ControlStore(root)

    try:
        yield make
    finally:
        shutil.rmtree(root, ignore_errors=True)


def make_durable_dispatcher(store, tools, *, service=None, policy=None,
                            clock=None):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    ledger = MinimalLedger(store)
    kwargs = {
        "idempotency_store": ControlStoreIdempotencyStore(store),
        "ledger": ledger,
    }
    if service is not None:
        kwargs["approval_verifier"] = service.verifier()
    if policy is not None:
        kwargs["retry_policy"] = policy
    if clock is not None:
        kwargs["retry_clock"] = clock
        kwargs["retry_sleep"] = clock.sleep
    dispatcher = AsyncToolDispatcher(
        registry.function_mappings, registry.function_info, **kwargs
    )
    return dispatcher, ledger


# ---------------------------------------------------------------------------
# Provider (fake LiteLLM) fault injection scenarios
# ---------------------------------------------------------------------------


def test_provider_429_with_retry_after_then_success():
    error = FakeStatusError(429, headers={"Retry-After": "2"})
    fake = ScriptedLiteLLM([error, SimpleNamespace(choices=["ok"])])
    policy = RetryPolicy(
        max_retries=2, base_delay=1, max_delay=10, jitter=0, full_jitter=False
    )
    clock = FakeClock()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=policy,
        retry_clock=clock,
        retry_sleep=clock.sleep,
    )

    response = client.chat.completions.create(model="m", messages=[])

    assert response.choices == ["ok"]
    assert len(fake.calls) == 2
    assert clock.sleeps == [2.0]  # Retry-After floor beats the 1s base backoff
    assert clock.now == 2.0
    assert all(call["num_retries"] == 0 for call in fake.calls)
    successes = int(response.choices == ["ok"] and len(fake.calls) == 2)
    record_metrics(
        scenario="provider_429_retry_after_success",
        trials=1,
        successes=successes,
        attempts=[len(fake.calls)],
        notes="429 + Retry-After=2s：等待 2.0s 后第 2 次请求成功；SDK 隐式重试 num_retries=0",
    )


def test_provider_connection_failure_then_success():
    error = ConnectionError("connection reset before response")
    fake = ScriptedLiteLLM([error, SimpleNamespace(choices=["ok"])])
    clock = FakeClock()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_clock=clock,
        retry_sleep=clock.sleep,
    )

    response = client.chat.completions.create(model="m", messages=[])

    assert response.choices == ["ok"]
    assert len(fake.calls) == 2
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] == pytest.approx(TINY_DELAY)
    successes = int(response.choices == ["ok"] and len(fake.calls) == 2)
    record_metrics(
        scenario="provider_connection_failure_success",
        trials=1,
        successes=successes,
        attempts=[len(fake.calls)],
        notes="首次 ConnectionError 后按策略退避，第 2 次成功",
    )


def test_provider_5xx_then_success():
    statuses = (500, 502, 503, 504)
    attempts = []
    successes = 0
    for status in statuses:
        fake = ScriptedLiteLLM(
            [FakeStatusError(status), SimpleNamespace(choices=["ok"])]
        )
        clock = FakeClock()
        client = LiteLLMClient(
            litellm_module=fake,
            retry_policy=tiny_policy(),
            retry_clock=clock,
            retry_sleep=clock.sleep,
        )

        response = client.chat.completions.create(model="m", messages=[])

        assert response.choices == ["ok"]
        assert len(fake.calls) == 2
        assert len(clock.sleeps) == 1
        attempts.append(len(fake.calls))
        if response.choices == ["ok"] and len(fake.calls) == 2:
            successes += 1

    assert attempts == [2, 2, 2, 2]
    record_metrics(
        scenario="provider_5xx_success",
        trials=len(statuses),
        successes=successes,
        attempts=attempts,
        notes="500/502/503/504 各自在第 2 次尝试成功",
    )


def test_provider_auth_failure_401_403_not_retried():
    attempts = []
    successes = 0
    for status in (401, 403):
        error = FakeStatusError(status)
        fake = ScriptedLiteLLM([error])
        clock = FakeClock()
        client = LiteLLMClient(
            litellm_module=fake,
            retry_policy=tiny_policy(),
            retry_clock=clock,
            retry_sleep=clock.sleep,
        )

        with pytest.raises(FakeStatusError) as info:
            client.chat.completions.create(model="m", messages=[])

        assert info.value is error
        assert len(fake.calls) == 1
        assert clock.sleeps == []
        attempts.append(len(fake.calls))
        if info.value is error and len(fake.calls) == 1 and clock.sleeps == []:
            successes += 1

    assert attempts == [1, 1]
    assert all(count == 1 for count in attempts)
    record_metrics(
        scenario="provider_auth_401_403_no_retry",
        trials=2,
        successes=successes,
        attempts=attempts,
        notes="401/403 不可重试：每次调用尝试次数=1，无休眠",
    )


def test_provider_stream_interrupted_after_delivery_is_not_transparently_retried():
    chunk = SimpleNamespace(id="chunk-1")
    error = ConnectionError("stream dropped after first chunk")
    fake = ScriptedLiteLLM([make_stream(chunk, error=error)])
    clock = FakeClock()
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=tiny_policy(),
        retry_clock=clock,
        retry_sleep=clock.sleep,
    )

    stream = client.chat.completions.create(model="m", messages=[], stream=True)
    received = []
    raised = None
    try:
        for item in stream:
            received.append(item)
    except ConnectionError as exc:
        raised = exc

    assert raised is error
    assert received == [chunk]
    assert len(fake.calls) == 1
    assert clock.sleeps == []
    successes = int(raised is error and received == [chunk] and len(fake.calls) == 1)
    record_metrics(
        scenario="provider_stream_interrupted_after_delivery_no_retry",
        trials=1,
        successes=successes,
        attempts=[len(fake.calls)],
        notes="首个 chunk 已交付后流中断：不透明重放次数=0，仅 1 次请求",
    )


def test_retry_budget_exhausted_stops_attempts():
    policy = RetryPolicy(
        max_retries=5, base_delay=0.5, max_delay=10, jitter=0, full_jitter=False
    )
    clock = FakeClock()
    budget = FakeRetryBudget(limit=1)
    calls = []
    failure = BackendFailure(
        "transient", category="transient", retryable=True, safe_to_retry=True
    )

    def fn():
        calls.append(clock.now)
        raise failure

    raised = None
    try:
        policy.execute(fn, clock=clock.time, sleep=clock.sleep, budget=budget)
    except BackendFailure as exc:
        raised = exc

    assert raised is failure
    assert calls == [0.0]
    assert budget.reserved == [1, 2]
    assert len(budget.settled) == 1 and budget.settled[0][1] is False
    assert budget.released == []
    assert clock.sleeps == [0.5]
    assert clock.now == 0.5
    successes = int(raised is failure and len(calls) == 1)
    record_metrics(
        scenario="retry_budget_exhausted_stops",
        trials=1,
        successes=successes,
        attempts=[len(calls)],
        notes="预算只允许 1 次执行；第 2 次预留被拒绝后终止，未继续到 max_retries=5",
    )


def test_retry_deadline_exhausted_stops_retries():
    policy = RetryPolicy(
        max_retries=5, base_delay=1, max_delay=10, jitter=0, full_jitter=False
    )
    attempts = []
    successes = 0

    # --- tool dispatcher deadline ---
    calls = []

    def reader(value="x"):
        calls.append(value)
        raise ConnectionError("still down")

    attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [reader], policy=policy, clock=clock, sleep=clock.sleep
    )

    result = asyncio.run(
        dispatcher.dispatch(
            "reader", {"value": "x"}, session_id="deadline-tool",
            retry_deadline=2.5,
        )
    )

    assert isinstance(result, str) and "[LA-TOOL]" in result
    assert len(calls) == 2
    assert clock.sleeps == [1.0]
    assert clock.now == 1.0
    attempts.append(len(calls))
    if isinstance(result, str) and "[LA-TOOL]" in result and len(calls) == 2:
        successes += 1

    # --- provider deadline ---
    clock2 = FakeClock()
    fake = ScriptedLiteLLM([FakeStatusError(503) for _ in range(4)])
    client = LiteLLMClient(
        litellm_module=fake,
        retry_policy=policy,
        retry_clock=clock2,
        retry_sleep=clock2.sleep,
        retry_deadline=2.5,
    )
    raised = None
    try:
        client.chat.completions.create(model="m", messages=[])
    except FakeStatusError as exc:
        raised = exc

    assert raised is not None
    assert len(fake.calls) == 2
    assert clock2.sleeps == [1.0]
    assert clock2.now == 1.0
    attempts.append(len(fake.calls))
    if raised is not None and len(fake.calls) == 2 and clock2.now <= 2.5:
        successes += 1

    record_metrics(
        scenario="retry_deadline_exhausted_stops",
        trials=2,
        successes=successes,
        attempts=attempts,
        notes="工具与模型适配器在 deadline=2.5 下均只执行 2 次尝试(t=0,1)，未跨越 deadline",
    )


# ---------------------------------------------------------------------------
# Tool dispatcher / approval / ledger fault injection scenarios
# ---------------------------------------------------------------------------


def test_tool_pre_execution_failure_retries_and_succeeds():
    successes = 0
    attempts = []

    # --- read_only transient failure before response ---
    reader_calls = []

    def reader(value="x"):
        reader_calls.append(value)
        if len(reader_calls) == 1:
            raise ConnectionError("connection refused before response")
        return "ok"

    attach_tool_info(reader, "reader", side_effect=SIDE_EFFECT_READ_ONLY)
    reader_clock = FakeClock()
    reader_dispatcher = make_dispatcher(
        [reader], policy=tiny_policy(), clock=reader_clock, sleep=reader_clock.sleep
    )
    reader_result = asyncio.run(
        reader_dispatcher.dispatch("reader", {"value": "x"}, session_id="pre-exec-read")
    )
    assert reader_result == "ok"
    assert reader_calls == ["x", "x"]
    assert len(reader_clock.sleeps) == 1
    attempts.append(len(reader_calls))
    if reader_result == "ok" and reader_calls == ["x", "x"]:
        successes += 1

    # --- write tool explicit pre-dispatch failure (safe_to_retry=True) ---
    writer_attempts = []
    effects = []

    def writer(value="x"):
        writer_attempts.append(value)
        if len(writer_attempts) == 1:
            raise BackendFailure(
                "request not dispatched",
                category="transient",
                retryable=True,
                safe_to_retry=True,
            )
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = RecordingLedger()
    write_clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=write_clock,
        sleep=write_clock.sleep,
    )
    params = {"value": "x"}
    session = "pre-exec-write"
    token = service.issue_for_tool("writer", params, context, session_id=session)

    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id=session,
            approval_token=token, security_context=context,
        )
    )

    key = dispatcher._build_idempotency_key("writer", params, session)
    assert result == "written"
    assert writer_attempts == ["x", "x"]
    assert effects == ["x"]
    assert ledger.reserved == [key]
    assert ledger.settled == [key]
    assert ledger.frozen == [] and ledger.released == []
    assert token.consumed_at is not None

    # replay of the same key returns cached result without another execution
    replay = asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session,
                            security_context=context)
    )
    assert replay == "written"
    assert writer_attempts == ["x", "x"]
    assert effects == ["x"]
    attempts.append(len(writer_attempts))
    if result == "written" and replay == "written" and effects == ["x"]:
        successes += 1

    duplicate_side_effects = max(0, len(effects) - 1)
    record_metrics(
        scenario="tool_pre_execution_failure_retry_success",
        trials=2,
        successes=successes,
        attempts=attempts,
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        notes="read_only 2 次调用后成功；write 仅显式声明未执行(BackendFailure safe_to_retry=True)才在同一审批/Ledger 预留内重试，提交副作用 1 次",
    )


def test_write_tool_post_commit_response_loss_marks_unknown_without_rerun():
    attempts = []
    effects = []
    observed = {"unknown": False, "auto_retries": 0}

    def writer(value="x"):
        if observed["unknown"]:
            observed["auto_retries"] += 1
        attempts.append(value)
        effects.append(value)  # side effect committed, response then lost
        raise ConnectionError("response lost after commit")

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = RecordingLedger()
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    params = {"value": "x"}
    session = "post-commit"
    token = service.issue_for_tool("writer", params, context, session_id=session)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    observed["unknown"] = True

    assert attempts == ["x"]
    assert effects == ["x"]
    assert clock.sleeps == []  # write tools never auto-retry after execution
    assert ledger.settled == [] and ledger.released == []
    assert len(ledger.frozen) == 1
    assert token.consumed_at is not None

    # Automatic replay with a fresh token still must not rerun the write.
    fresh_token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )

    assert attempts == ["x"]
    assert effects == ["x"]
    assert observed["auto_retries"] == 0
    assert fresh_token.consumed_at is None
    successes = int(
        len(attempts) == 1
        and len(effects) == 1
        and observed["auto_retries"] == 0
    )
    duplicate_side_effects = max(0, len(effects) - 1)
    record_metrics(
        scenario="write_tool_post_commit_response_lost_no_rerun",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        unknown_auto_retries=observed["auto_retries"],
        notes="write 提交后响应丢失→unknown 并冻结 Ledger；再次同键投递仍抛 IdempotencyUnknownError，不重跑、不消费新审批令牌",
    )


def test_concurrent_duplicate_same_key_executes_once_side_effect():
    calls = []
    effects = []

    async def writer(value="x"):
        calls.append(value)
        await asyncio.sleep(0.02)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    ledger = RecordingLedger()
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    params = {"value": "x"}
    session = "concurrent"
    duplicate_requests = 5
    tokens = [
        service.issue_for_tool("writer", params, context, session_id=session)
        for _ in range(duplicate_requests)
    ]

    async def scenario():
        return await asyncio.gather(*[
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
            for token in tokens
        ])

    results = asyncio.run(scenario())

    key = dispatcher._build_idempotency_key("writer", params, session)
    assert results == ["written"] * duplicate_requests
    assert calls == ["x"]
    assert effects == ["x"]
    assert ledger.reserved == [key]
    assert ledger.settled == [key]
    assert ledger.released == [] and ledger.frozen == []

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(
        results == ["written"] * duplicate_requests and len(effects) == 1
    )
    record_metrics(
        scenario="concurrent_same_key_single_side_effect",
        trials=1,
        successes=successes,
        attempts=[len(calls)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        notes="5 个并发同键写调用(各持同键有效审批令牌)仅 1 次实际执行/1 次副作用，其余等待并返回首结果",
    )


def test_crash_recovery_new_instance_returns_first_result(new_control_store):
    attempts = []
    effects = []

    def writer(value="x"):
        attempts.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "crash-completed"

    store_a = new_control_store()
    dispatcher_a, ledger_a = make_durable_dispatcher(
        store_a, [writer], service=service, policy=tiny_policy(), clock=FakeClock()
    )
    key = dispatcher_a._build_idempotency_key("writer", params, session)
    token = service.issue_for_tool("writer", params, context, session_id=session)
    first = asyncio.run(
        dispatcher_a.dispatch(
            "writer", params, session_id=session,
            approval_token=token, security_context=context,
        )
    )

    assert first == "written"
    assert attempts == ["x"] and effects == ["x"]
    assert ledger_a.get(key)["status"] == LEDGER_SETTLED

    # A fresh ControlStore/idempotency store/ledger/dispatcher simulates restart.
    store_b = new_control_store()
    dispatcher_b, ledger_b = make_durable_dispatcher(
        store_b, [writer], service=service, policy=tiny_policy(), clock=FakeClock()
    )
    second = asyncio.run(
        dispatcher_b.dispatch("writer", params, session_id=session,
                              security_context=context)
    )

    assert second == first == "written"
    assert attempts == ["x"]
    assert effects == ["x"]
    assert ledger_b.get(key)["status"] == LEDGER_SETTLED

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(second == first == "written" and len(effects) == 1)
    record_metrics(
        scenario="crash_recovery_completed_first_result",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        notes="新 ControlStore/Dispatcher/Ledger 实例同键重放返回首结果，重启后工具执行 0 次(累计 1 次)，Ledger 仍为 settled",
    )


def test_crash_recovery_unknown_key_not_rerun(new_control_store):
    attempts = []
    effects = []
    observed = {"unknown": False, "auto_retries": 0}

    def writer(value="x"):
        if observed["unknown"]:
            observed["auto_retries"] += 1
        attempts.append(value)
        effects.append(value)
        raise ConnectionError("response lost after commit")

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "crash-unknown"

    store_a = new_control_store()
    dispatcher_a, ledger_a = make_durable_dispatcher(
        store_a, [writer], service=service, policy=tiny_policy(), clock=FakeClock()
    )
    key = dispatcher_a._build_idempotency_key("writer", params, session)
    token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher_a.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    observed["unknown"] = True

    assert attempts == ["x"] and effects == ["x"]
    assert ledger_a.get(key)["status"] == LEDGER_FROZEN

    store_b = new_control_store()
    dispatcher_b, ledger_b = make_durable_dispatcher(
        store_b, [writer], service=service, policy=tiny_policy(), clock=FakeClock()
    )
    fresh_token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher_b.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )

    assert attempts == ["x"]
    assert effects == ["x"]
    assert observed["auto_retries"] == 0
    assert fresh_token.consumed_at is None
    assert ledger_b.get(key)["status"] == LEDGER_FROZEN

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(
        len(attempts) == 1
        and len(effects) == 1
        and observed["auto_retries"] == 0
    )
    record_metrics(
        scenario="crash_recovery_unknown_no_rerun",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        unknown_auto_retries=observed["auto_retries"],
        notes="首实例提交后 unknown 并冻结 Ledger；新实例同键调用仍抛 IdempotencyUnknownError，重启后工具执行 0 次(累计 1 次)",
    )


def test_ledger_settle_failure_surfaces_error_and_no_duplicate_side_effect():
    attempts = []
    effects = []

    def writer(value="x"):
        attempts.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "ledger-settle-fail"
    ledger = FaultyLedger(fail_settle=1)
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = service.issue_for_tool("writer", params, context, session_id=session)

    with pytest.raises(OSError, match="ledger settle write failed"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )

    # Side effect happened once, H2 is unknown (not pending) for reconciliation,
    # and Ledger settlement failed loudly and remains reserved.
    assert attempts == ["x"]
    assert effects == ["x"]
    assert dispatcher.idempotency_store._entries[key].status == "unknown"
    assert ledger.get(key)["status"] == "reserved"
    assert ledger.settle_attempts == [key]
    assert ledger.settled == []

    # Unknown is never auto-retried or auto-settled by a same-key replay.
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch("writer", params, session_id=session,
                                security_context=context)
        )
    assert attempts == ["x"]
    assert effects == ["x"]
    assert ledger.settle_attempts == [key]

    # Host reconciliation to completed converges H2 + Ledger; replay returns the
    # cached result without re-executing the side effect.
    asyncio.run(
        dispatcher.reconcile("writer", params, session_id=session,
                             status="completed", result="written")
    )
    replay = asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session,
                            security_context=context)
    )
    assert replay == "written"
    assert attempts == ["x"]
    assert effects == ["x"]
    assert ledger.settle_attempts == [key, key]
    assert ledger.settled == [key]
    assert ledger.get(key)["status"] == "settled"
    assert dispatcher.idempotency_store._entries[key].status == "completed"

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(replay == "written" and len(effects) == 1)
    record_metrics(
        scenario="ledger_settle_failure_no_duplicate",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        notes="ledger.settle 写入失败时异常上抛(非静默成功)且 H2 转 unknown；未知期间不自动重跑；reconcile completed 后 Ledger 收敛 settled，副作用仍为 1",
    )


def test_ledger_reserve_failure_fails_closed_then_retry_executes_once():
    attempts = []
    effects = []

    def writer(value="x"):
        attempts.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "ledger-reserve-fail"
    ledger = FaultyLedger(fail_reserve=1)
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    key = dispatcher._build_idempotency_key("writer", params, session)
    first_token = service.issue_for_tool("writer", params, context, session_id=session)

    with pytest.raises(OSError, match="ledger reserve write failed"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=first_token, security_context=context,
            )
        )

    # Fail-closed: tool did not run, H2 pending reservation was released, and
    # the error surfaced instead of a silent success.
    assert attempts == []
    assert effects == []
    assert ledger.reserve_attempts == [key]
    assert dispatcher.idempotency_store._entries.get(key) is None
    assert first_token.consumed_at is not None

    # Retrying with a fresh token and a working ledger executes exactly once.
    second_token = service.issue_for_tool("writer", params, context, session_id=session)
    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id=session,
            approval_token=second_token, security_context=context,
        )
    )

    assert result == "written"
    assert attempts == ["x"]
    assert effects == ["x"]
    assert ledger.reserve_attempts == [key, key]
    assert ledger.reserved == [key]
    assert ledger.settled == [key]

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(result == "written" and len(effects) == 1)
    record_metrics(
        scenario="ledger_reserve_failure_no_side_effect",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        notes="ledger.reserve 写入失败时工具执行 0 次、H2 预留释放、异常上抛；首次令牌已消费，换新令牌后执行 1 次并 settle",
    )


def test_ledger_freeze_failure_keeps_unknown_authoritative():
    attempts = []
    effects = []
    observed = {"unknown": False, "auto_retries": 0}

    def writer(value="x"):
        if observed["unknown"]:
            observed["auto_retries"] += 1
        attempts.append(value)
        effects.append(value)
        raise TimeoutError("write timed out after send")

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "ledger-freeze-fail"
    ledger = FaultyLedger(fail_freeze=1)
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = service.issue_for_tool("writer", params, context, session_id=session)

    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )
    observed["unknown"] = True

    # Freeze write failed, but the unknown H2 outcome stays authoritative and
    # the ledger is left reserved for later reconciliation.
    assert attempts == ["x"]
    assert effects == ["x"]
    assert len(ledger.freeze_attempts) == 1
    assert ledger.get(key)["status"] == "reserved"
    assert dispatcher.idempotency_store._entries[key].status == "unknown"

    fresh_token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )

    assert attempts == ["x"]
    assert effects == ["x"]
    assert observed["auto_retries"] == 0
    assert fresh_token.consumed_at is None

    # Reconciliation converges the reserved hold even though freeze failed.
    asyncio.run(
        dispatcher.reconcile("writer", params, session_id=session,
                             status="completed", result="written")
    )
    assert ledger.get(key)["status"] == "settled"
    assert ledger.settled == [key]
    assert dispatcher.idempotency_store._entries[key].status == "completed"
    replay = asyncio.run(
        dispatcher.dispatch("writer", params, session_id=session,
                            security_context=context)
    )
    assert replay == "written"
    assert attempts == ["x"]
    assert effects == ["x"]
    assert observed["auto_retries"] == 0

    duplicate_side_effects = max(0, len(effects) - 1)
    successes = int(
        replay == "written"
        and len(attempts) == 1
        and len(effects) == 1
        and observed["auto_retries"] == 0
    )
    record_metrics(
        scenario="ledger_freeze_failure_unknown_authoritative",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=duplicate_side_effects,
        unknown_auto_retries=observed["auto_retries"],
        notes="ledger.freeze 写入失败仍抛 IdempotencyUnknownError(unknown 以 H2 为准)；同键重试不重跑，Ledger 停留 reserved；reconcile completed 后收敛 settled",
    )


def test_ledger_release_failure_surfaces_error_without_side_effect():
    attempts = []
    effects = []

    def failing(value="x"):
        attempts.append(value)
        raise ValueError("explicit tool failure before any side effect")

    attach_tool_info(failing, "writer", side_effect=SIDE_EFFECT_WRITE)
    service = ApprovalService()
    context = make_security_context()
    params = {"value": "x"}
    session = "ledger-release-fail"
    ledger = FaultyLedger(fail_release=1)
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [failing],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    key = dispatcher._build_idempotency_key("writer", params, session)
    token = service.issue_for_tool("writer", params, context, session_id=session)

    with pytest.raises(OSError, match="ledger release write failed"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=token, security_context=context,
            )
        )

    # Tool ran once and failed explicitly without committing a side effect; the
    # ledger release failure surfaced as an error (not silent success).
    assert attempts == ["x"]
    assert effects == []
    assert ledger.release_attempts == [key]
    assert ledger.get(key)["status"] == "reserved"
    # The H2 reservation transitions to unknown (not pending) so it can be
    # reconciled and never blocks waiters forever.
    entry = dispatcher.idempotency_store._entries.get(key)
    assert entry is not None and entry.status == "unknown"

    # Unknown is never auto-retried, even with a fresh approval token.
    fresh_token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(IdempotencyUnknownError):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=fresh_token, security_context=context,
            )
        )
    assert attempts == ["x"]
    assert effects == []
    assert fresh_token.consumed_at is None

    # Reconcile the explicit tool failure -> ledger released, H2 failed.
    asyncio.run(
        dispatcher.reconcile(
            "writer", params, session_id=session,
            status="failed",
            error=ValueError("explicit tool failure before any side effect"),
        )
    )
    assert ledger.get(key)["status"] == "released"
    assert ledger.release_attempts == [key, key]
    entry = dispatcher.idempotency_store._entries.get(key)
    assert entry is not None and entry.status == "failed"

    replay_token = service.issue_for_tool("writer", params, context, session_id=session)
    with pytest.raises(ValueError, match="explicit tool failure"):
        asyncio.run(
            dispatcher.dispatch(
                "writer", params, session_id=session,
                approval_token=replay_token, security_context=context,
            )
        )
    assert attempts == ["x"]
    assert effects == []
    assert replay_token.consumed_at is None

    successes = int(
        attempts == ["x"]
        and effects == []
        and entry.status == "failed"
        and ledger.get(key)["status"] == "released"
    )
    record_metrics(
        scenario="ledger_release_failure_no_side_effect",
        trials=1,
        successes=successes,
        attempts=[len(attempts)],
        side_effects=len(effects),
        duplicate_side_effects=0,
        notes="ledger.release 写入失败时异常上抛且无副作用；H2 转 unknown 不阻塞等待，未知不自动重跑；reconcile failed 后 Ledger 收敛 released",
    )


def test_expired_approval_not_executed():
    calls = []
    effects = []

    def writer(value="x"):
        calls.append(value)
        effects.append(value)
        return "written"

    attach_tool_info(writer, "writer", side_effect=SIDE_EFFECT_WRITE)

    class DatetimeClock:
        def __init__(self, current):
            self.current = current

        def __call__(self):
            return self.current

    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    datetime_clock = DatetimeClock(start)
    service = ApprovalService(clock=datetime_clock)
    context = make_security_context()
    ledger = RecordingLedger()
    clock = FakeClock()
    dispatcher = make_dispatcher(
        [writer],
        service=service,
        ledger=ledger,
        policy=tiny_policy(),
        clock=clock,
        sleep=clock.sleep,
    )
    params = {"value": "x"}
    session = "expired-approval"
    token = service.issue_for_tool(
        "writer", params, context, session_id=session, ttl_seconds=30
    )

    datetime_clock.current = start + timedelta(seconds=31)
    result = asyncio.run(
        dispatcher.dispatch(
            "writer", params, session_id=session,
            approval_token=token, security_context=context,
        )
    )

    key = dispatcher._build_idempotency_key("writer", params, session)
    assert "LA-APPROVAL" in result
    assert "expired" in result
    assert calls == []
    assert effects == []
    assert key not in dispatcher.idempotency_store._entries
    assert ledger.reserved == [] and ledger.settled == [] and ledger.frozen == []
    assert token.consumed_at is None
    successes = int(
        "LA-APPROVAL" in result
        and "expired" in result
        and calls == []
        and effects == []
        and key not in dispatcher.idempotency_store._entries
    )
    record_metrics(
        scenario="expired_approval_not_executed",
        trials=1,
        successes=successes,
        attempts=[len(calls)],
        side_effects=len(effects),
        duplicate_side_effects=0,
        notes="过期审批令牌被拒(LA-APPROVAL expired)：工具执行 0 次、令牌未消费、无 H2 预留、Ledger 无预留",
    )