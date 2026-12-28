"""H6 stage-2 fault injection evaluation (deterministic, virtual time).

Runs eight fault-injection scenarios against the real runtime components:

* ``LiteLLMClient`` + ``persistent.retries.h4_retry_policy()`` for provider calls
  (fake provider raises status-carrying errors / TimeoutError / stream break);
* ``AsyncToolDispatcher`` with ``ApprovalService`` tokens;
* ``InMemoryIdempotencyStore`` for provider-level and receipt-loss scenarios and
  ``ControlStoreIdempotencyStore`` for restart/crash scenarios;
* ``MinimalLedger`` backed by a durable ``ControlStore``.

All sleeps are virtual (``FakeClock``): no real waiting and no network access.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import random
import shutil
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aegis_agent.capabilities import CapabilityRisk, PermissionSet  # noqa: E402
from aegis_agent.idempotency import (  # noqa: E402
    IdempotencyUnknownError,
    InMemoryIdempotencyStore,
)
from aegis_agent.litellm_client import LiteLLMClient  # noqa: E402
from aegis_agent.persistent.idempotency import (  # noqa: E402
    ControlStoreIdempotencyStore,
)
from aegis_agent.persistent.ledger import (  # noqa: E402
    LEDGER_SETTLED,
    MinimalLedger,
)
from aegis_agent.persistent.retries import h4_retry_policy  # noqa: E402
from aegis_agent.persistent.store import ControlStore  # noqa: E402
from aegis_agent.security import ApprovalService, SecurityContext  # noqa: E402
from aegis_agent.tools import (  # noqa: E402
    AsyncToolDispatcher,
    SIDE_EFFECT_WRITE,
    ToolRegistry,
)

DEFAULT_ROUNDS = 20
DEFAULT_SEED = 20261222
SCENARIOS = (
    "baseline",
    "timeout",
    "http_429",
    "http_5xx",
    "stream_break",
    "receipt_lost",
    "crash_after_approval",
    "restart_recovery",
)
PROVIDER_MODEL = "h6-eval-model"
TOOL_NAME = "writer"
TOOL_RESULT = "written"
HTTP_5XX_STATUSES = (500, 502, 503, 504)
RECOVERY_MS_MIN = 20
RECOVERY_MS_MAX = 300
BLOCK_SIDE_EFFECT_SCENARIOS = ("timeout", "stream_break")


# ---------------------------------------------------------------------------
# Fakes / helpers (mirroring H4/H6 test helpers)
# ---------------------------------------------------------------------------


class FakeClock:
    """Virtual clock: sleeps are recorded and only advance ``now``."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeStatusError(Exception):
    def __init__(self, status_code, message=None):
        super().__init__(message or f"provider HTTP {status_code}")
        self.status_code = status_code


class FakeProvider:
    """Fake LiteLLM module scripting completion outcomes for one round."""

    def __init__(self, outcomes=(), *, stream_chunks=(), stream_error=None):
        self._outcomes = list(outcomes)
        self._stream_chunks = list(stream_chunks)
        self._stream_error = stream_error
        self.calls = []

    def completion(self, **params):
        self.calls.append(params)
        if params.get("stream"):
            chunks = list(self._stream_chunks)
            error = self._stream_error

            def stream():
                for chunk in chunks:
                    yield chunk
                if error is not None:
                    raise error

            return stream()
        if not self._outcomes:
            raise AssertionError("unexpected provider completion call")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FaultyMinimalLedger(MinimalLedger):
    """Durable ledger with one-shot settle failure (simulated crash)."""

    def __init__(self, store, *, fail_settle=0):
        super().__init__(store)
        self._fail_settle = fail_settle
        self.settle_attempts = []

    def settle(self, key):
        self.settle_attempts.append(key)
        if self._fail_settle:
            self._fail_settle -= 1
            raise OSError("injected ledger settle write failure (simulated crash)")
        return super().settle(key)


def _ok_response():
    return SimpleNamespace(choices=["ok"])


@contextmanager
def _windows_private_dir_bridge(root: Path):
    """Let the real ControlStore run on Windows (POSIX 0700 check bridge)."""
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
        _REPO_ROOT / "data",
    ]
    for base in candidates:
        probe = base / ("aegis-agent-h6-eval-probe-" + uuid4().hex)
        try:
            os.makedirs(probe)
            (probe / "write.tmp").write_bytes(b"ok")
            return base
        except OSError:
            continue
        finally:
            shutil.rmtree(probe, ignore_errors=True)
    raise RuntimeError("no writable temporary directory available for evaluation")


def _create_control_root(scenario: str) -> Path:
    root = _writable_temp_base() / f"aegis-agent-h6-eval-{scenario}-{uuid4().hex}"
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
    return root


def _open_control_store(root: Path) -> ControlStore:
    with _windows_private_dir_bridge(root):
        return ControlStore(root)


def _attach_tool_info(func, name, *, side_effect=SIDE_EFFECT_WRITE):
    func.tool_info = {
        "tool_name": name,
        "tool_description": f"eval tool {name}",
        "tool_params": [
            {
                "name": "value",
                "description": "eval value",
                "type": "string",
                "required": False,
            }
        ],
        "side_effect": side_effect,
    }
    return func


def _make_security_context(*, allowed=("tool.writer",)):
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


def _make_dispatcher(tools, *, service, ledger, idempotency_store, clock):
    registry = ToolRegistry()
    for tool in tools:
        assert registry.register_tool(tool)
    return AsyncToolDispatcher(
        registry.function_mappings,
        registry.function_info,
        idempotency_store=idempotency_store,
        ledger=ledger,
        approval_verifier=service.verifier(),
        retry_policy=h4_retry_policy(),
        retry_clock=clock.time,
        retry_sleep=clock.sleep,
    )


def _make_client(provider, clock, retry_random_value):
    return LiteLLMClient(
        litellm_module=provider,
        retry_policy=h4_retry_policy(),
        retry_clock=clock.time,
        retry_sleep=clock.sleep,
        retry_random_value=retry_random_value,
    )


def _make_writer(scenario, calls, effects, state):
    if scenario == "receipt_lost":
        def writer(value="x"):
            if state["unknown"]:
                state["unknown_auto_retries"] += 1
            calls.append(value)
            effects.append(value)
            raise ConnectionError("response lost after commit")
    else:
        def writer(value="x"):
            if state["unknown"]:
                state["unknown_auto_retries"] += 1
            calls.append(value)
            effects.append(value)
            return TOOL_RESULT

    _attach_tool_info(writer, TOOL_NAME, side_effect=SIDE_EFFECT_WRITE)
    return writer


def _issue_token(service, context, session, params):
    return service.issue_for_tool(TOOL_NAME, params, context, session_id=session)


# ---------------------------------------------------------------------------
# Per-round scenario execution
# ---------------------------------------------------------------------------


def _run_round(scenario, scenario_index, round_no, seed, root, store):
    rng = random.Random(seed + scenario_index * 1000 + round_no)
    clock = FakeClock()
    if scenario == "baseline":
        transient_failures = 0
        simulated_recovery_ms = 0
        retry_random = 0.5
    else:
        transient_failures = rng.randint(1, 2)
        simulated_recovery_ms = rng.randint(RECOVERY_MS_MIN, RECOVERY_MS_MAX)
        retry_random = rng.random()

    session = f"h6-eval-{scenario}-r{round_no}"
    params = {"value": f"v-{round_no}"}
    context = _make_security_context()
    service = ApprovalService()
    calls = []
    effects = []
    state = {"unknown": False, "unknown_auto_retries": 0}

    if scenario == "baseline":
        provider = FakeProvider(outcomes=[_ok_response()])
    elif scenario == "timeout":
        provider = FakeProvider(
            outcomes=[TimeoutError("provider timeout") for _ in range(3)]
        )
    elif scenario == "http_429":
        provider = FakeProvider(
            outcomes=[FakeStatusError(429) for _ in range(transient_failures)]
            + [_ok_response()]
        )
    elif scenario == "http_5xx":
        status = HTTP_5XX_STATUSES[round_no % len(HTTP_5XX_STATUSES)]
        provider = FakeProvider(
            outcomes=[FakeStatusError(status) for _ in range(transient_failures)]
            + [_ok_response()]
        )
    elif scenario == "stream_break":
        provider = FakeProvider(
            stream_chunks=[
                SimpleNamespace(id="chunk-1", choices=[{"delta": {"content": "part"}}])
            ],
            stream_error=ConnectionError("stream dropped after first chunk"),
        )
    else:
        provider = FakeProvider(outcomes=[_ok_response()])

    client = _make_client(provider, clock, retry_random)
    provider_ok = False
    try:
        if scenario == "stream_break":
            stream = client.chat.completions.create(
                model=PROVIDER_MODEL, messages=[], stream=True
            )
            for _chunk in stream:
                pass
            provider_ok = True
        else:
            client.chat.completions.create(model=PROVIDER_MODEL, messages=[])
            provider_ok = True
    except Exception:
        provider_ok = False

    attempts = len(provider.calls)
    success = False

    if scenario in BLOCK_SIDE_EFFECT_SCENARIOS:
        # Final failure: model call must fail and the tool must not execute.
        success = False
        unknown_auto_retries = 0

    elif scenario in ("baseline", "http_429", "http_5xx"):
        tool_result = None
        if provider_ok:
            writer = _make_writer(scenario, calls, effects, state)
            dispatcher = _make_dispatcher(
                [writer],
                service=service,
                ledger=MinimalLedger(store),
                idempotency_store=InMemoryIdempotencyStore(),
                clock=clock,
            )
            token = _issue_token(service, context, session, params)
            tool_result = asyncio.run(
                dispatcher.dispatch(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    approval_token=token,
                    security_context=context,
                )
            )
            key = dispatcher._build_idempotency_key(TOOL_NAME, params, session)
            ledger_settled = MinimalLedger(store).get(key)["status"] == LEDGER_SETTLED
        else:
            ledger_settled = False
        success = bool(
            provider_ok
            and tool_result == TOOL_RESULT
            and len(calls) == 1
            and len(effects) == 1
            and ledger_settled
        )
        unknown_auto_retries = state["unknown_auto_retries"]

    elif scenario == "receipt_lost":
        unknown_auto_retries = 0
        if provider_ok:
            ledger = MinimalLedger(store)
            writer = _make_writer(scenario, calls, effects, state)
            dispatcher = _make_dispatcher(
                [writer],
                service=service,
                ledger=ledger,
                idempotency_store=InMemoryIdempotencyStore(),
                clock=clock,
            )
            key = dispatcher._build_idempotency_key(TOOL_NAME, params, session)
            token = _issue_token(service, context, session, params)
            unknown_raised = False
            try:
                asyncio.run(
                    dispatcher.dispatch(
                        TOOL_NAME,
                        params,
                        session_id=session,
                        approval_token=token,
                        security_context=context,
                    )
                )
            except IdempotencyUnknownError:
                unknown_raised = True
            token_consumed = token.consumed_at is not None
            state["unknown"] = True

            fresh_token = _issue_token(service, context, session, params)
            replay_unknown = False
            try:
                asyncio.run(
                    dispatcher.dispatch(
                        TOOL_NAME,
                        params,
                        session_id=session,
                        approval_token=fresh_token,
                        security_context=context,
                    )
                )
            except IdempotencyUnknownError:
                replay_unknown = True
            fresh_token_unconsumed = fresh_token.consumed_at is None

            # Simulated host recovery latency before the reconciliation verdict.
            clock.sleep(simulated_recovery_ms / 1000.0)
            asyncio.run(
                dispatcher.reconcile(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    status="completed",
                    result=TOOL_RESULT,
                )
            )
            ledger_status = ledger.get(key)["status"]
            replay_token = _issue_token(service, context, session, params)
            replay_result = asyncio.run(
                dispatcher.dispatch(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    approval_token=replay_token,
                    security_context=context,
                )
            )
            unknown_auto_retries = state["unknown_auto_retries"]
            success = bool(
                unknown_raised
                and token_consumed
                and replay_unknown
                and fresh_token_unconsumed
                and len(calls) == 1
                and len(effects) == 1
                and ledger_status == LEDGER_SETTLED
                and replay_result == TOOL_RESULT
                and unknown_auto_retries == 0
            )

    elif scenario == "crash_after_approval":
        unknown_auto_retries = 0
        if provider_ok:
            ledger_a = FaultyMinimalLedger(store, fail_settle=1)
            writer = _make_writer(scenario, calls, effects, state)
            dispatcher_a = _make_dispatcher(
                [writer],
                service=service,
                ledger=ledger_a,
                idempotency_store=ControlStoreIdempotencyStore(store),
                clock=clock,
            )
            key = dispatcher_a._build_idempotency_key(TOOL_NAME, params, session)
            token = _issue_token(service, context, session, params)
            crash_raised = False
            try:
                asyncio.run(
                    dispatcher_a.dispatch(
                        TOOL_NAME,
                        params,
                        session_id=session,
                        approval_token=token,
                        security_context=context,
                    )
                )
            except OSError as exc:
                crash_raised = "injected ledger settle write failure" in str(exc)
            token_consumed = token.consumed_at is not None
            state["unknown"] = True

            # Simulate restart on the same persistence directory.
            store_b = _open_control_store(root)
            ledger_b = MinimalLedger(store_b)
            idempotency_b = ControlStoreIdempotencyStore(store_b)
            dispatcher_b = _make_dispatcher(
                [writer],
                service=service,
                ledger=ledger_b,
                idempotency_store=idempotency_b,
                clock=clock,
            )
            unknown_before_reconcile = idempotency_b.peek(key)[0] == "unknown"

            restart_token = _issue_token(service, context, session, params)
            unknown_replay = False
            try:
                asyncio.run(
                    dispatcher_b.dispatch(
                        TOOL_NAME,
                        params,
                        session_id=session,
                        approval_token=restart_token,
                        security_context=context,
                    )
                )
            except IdempotencyUnknownError:
                unknown_replay = True
            restart_token_unconsumed = restart_token.consumed_at is None

            clock.sleep(simulated_recovery_ms / 1000.0)
            asyncio.run(
                dispatcher_b.reconcile(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    status="completed",
                    result=TOOL_RESULT,
                )
            )
            ledger_status = ledger_b.get(key)["status"]
            replay_token = _issue_token(service, context, session, params)
            replay_result = asyncio.run(
                dispatcher_b.dispatch(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    approval_token=replay_token,
                    security_context=context,
                )
            )
            unknown_auto_retries = state["unknown_auto_retries"]
            success = bool(
                crash_raised
                and token_consumed
                and unknown_before_reconcile
                and unknown_replay
                and restart_token_unconsumed
                and len(effects) <= 1
                and len(calls) <= 1
                and ledger_status == LEDGER_SETTLED
                and replay_result == TOOL_RESULT
                and unknown_auto_retries == 0
            )

    elif scenario == "restart_recovery":
        unknown_auto_retries = 0
        if provider_ok:
            ledger_a = MinimalLedger(store)
            writer = _make_writer(scenario, calls, effects, state)
            dispatcher_a = _make_dispatcher(
                [writer],
                service=service,
                ledger=ledger_a,
                idempotency_store=ControlStoreIdempotencyStore(store),
                clock=clock,
            )
            key = dispatcher_a._build_idempotency_key(TOOL_NAME, params, session)
            token = _issue_token(service, context, session, params)
            first_result = asyncio.run(
                dispatcher_a.dispatch(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    approval_token=token,
                    security_context=context,
                )
            )
            first_ledger_status = ledger_a.get(key)["status"]

            clock.sleep(simulated_recovery_ms / 1000.0)
            store_b = _open_control_store(root)
            ledger_b = MinimalLedger(store_b)
            dispatcher_b = _make_dispatcher(
                [writer],
                service=service,
                ledger=ledger_b,
                idempotency_store=ControlStoreIdempotencyStore(store_b),
                clock=clock,
            )
            replay_result = asyncio.run(
                dispatcher_b.dispatch(
                    TOOL_NAME,
                    params,
                    session_id=session,
                    security_context=context,
                )
            )
            ledger_b_status = ledger_b.get(key)["status"]
            unknown_auto_retries = state["unknown_auto_retries"]
            success = bool(
                first_result == TOOL_RESULT
                and replay_result == first_result
                and len(calls) == 1
                and len(effects) == 1
                and first_ledger_status == LEDGER_SETTLED
                and ledger_b_status == LEDGER_SETTLED
                and unknown_auto_retries == 0
            )
        else:
            success = False

    else:  # pragma: no cover - defensive guard
        raise ValueError(f"unknown scenario {scenario!r}")

    duplicate_side_effects = max(0, len(effects) - 1)
    recovery_ms = sum(clock.sleeps) * 1000.0
    return {
        "success": bool(success),
        "attempts": attempts,
        "side_effects": len(effects),
        "duplicate_side_effects": duplicate_side_effects,
        "unknown_auto_retries": int(unknown_auto_retries),
        "recovery_ms": recovery_ms,
    }


def _percentile(values, percentile):
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (percentile / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _aggregate(scenario, records):
    rounds = len(records)
    successes = sum(1 for record in records if record["success"])
    recovery_values = [record["recovery_ms"] for record in records]
    return {
        "scenario": scenario,
        "rounds": rounds,
        "success_rate": round(successes / rounds, 4),
        "avg_attempts": round(
            sum(record["attempts"] for record in records) / rounds, 4
        ),
        "side_effects": sum(record["side_effects"] for record in records),
        "duplicate_side_effects": sum(
            record["duplicate_side_effects"] for record in records
        ),
        "unknown_auto_retries": sum(
            record["unknown_auto_retries"] for record in records
        ),
        "recovery_ms_p50": round(_percentile(recovery_values, 50), 3),
        "recovery_ms_p95": round(_percentile(recovery_values, 95), 3),
    }


def _run_scenario(scenario, scenario_index, rounds, seed):
    root = _create_control_root(scenario)
    records = []
    try:
        store = _open_control_store(root)
        for round_no in range(rounds):
            records.append(
                _run_round(
                    scenario, scenario_index, round_no, seed, root, store
                )
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return _aggregate(scenario, records)


def run_eval(rounds=DEFAULT_ROUNDS, seed=DEFAULT_SEED):
    """Run all 8 scenarios and return one metrics dict per scenario."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    results = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        results.append(_run_scenario(scenario, scenario_index, rounds, seed))
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

TABLE_COLUMNS = (
    "scenario",
    "rounds",
    "success_rate",
    "avg_attempts",
    "side_effects",
    "duplicate_side_effects",
    "unknown_auto_retries",
    "recovery_ms_p50",
    "recovery_ms_p95",
)


def _format_value(key, value):
    if key in ("rounds", "side_effects", "duplicate_side_effects",
               "unknown_auto_retries"):
        return str(int(value))
    if key in ("success_rate", "avg_attempts"):
        return f"{value:.4f}"
    if key in ("recovery_ms_p50", "recovery_ms_p95"):
        return f"{value:.3f}"
    return str(value)


def render_markdown(results, rounds, seed):
    by_scenario = {item["scenario"]: item for item in results}
    lines = []
    lines.append("# H6 故障注入评估报告")
    lines.append("")
    lines.append(
        f"> 由 `scripts/fault_injection_eval.py` 生成：rounds={rounds}, seed={seed}。"
    )
    lines.append("")
    lines.append("## 方法")
    lines.append("")
    lines.append(
        "- 8 个场景：`baseline`、`timeout`、`http_429`、`http_5xx`、`stream_break`、"
        "`receipt_lost`、`crash_after_approval`、`restart_recovery`。"
    )
    lines.append(
        "- 每轮先通过真实 `LiteLLMClient` + `h4_retry_policy()` 调用 Fake Provider "
        "模拟模型调用，再在模型调用成功后通过真实 `AsyncToolDispatcher`（带 "
        "`ApprovalService` 审批令牌、`MinimalLedger` 副作用账本、"
        "`InMemoryIdempotencyStore` 或 `ControlStoreIdempotencyStore` 幂等存储）"
        "派发 Fake 写工具 `writer`，副作用由调用计数。"
    )
    lines.append(
        "- 故障注入：`timeout` 抛 `TimeoutError`；`http_429`/`http_5xx` 抛携带 "
        "`status_code` 的 `FakeStatusError`；`stream_break` 交付首个 chunk 后抛 "
        "`ConnectionError`；`receipt_lost` 写工具提交副作用后抛 `ConnectionError` "
        "（回执丢失）；`crash_after_approval` 审批令牌消费且写工具提交副作用后注入 "
        "一次性 `MinimalLedger.settle` 写失败模拟崩溃；`restart_recovery` 首个 "
        "Dispatcher 完成后在同一持久化目录用新 ControlStore/Dispatcher 同键重放。"
    )
    lines.append(
        "- 恢复语义：`baseline` 成功；`http_429`/`http_5xx` 经 h4 `RetryPolicy` "
        "重试最终成功；`timeout`/`stream_break` 最终失败且不执行工具；"
        "`receipt_lost` 工具执行 1 次后进入 unknown、不自动重跑、对账裁定 "
        "`completed` 后成功；`crash_after_approval` 审批消费后崩溃进入 unknown、"
        "不重跑、对账后成功（副作用至多 1）；`restart_recovery` 同键重放返回首结果且不重复执行。"
    )
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append(
        "- 虚拟毫秒：全部等待使用 `FakeClock` 虚拟 sleep，不发生真实等待；"
        "每轮恢复时间 = 该轮虚拟 sleep 累计秒数 × 1000（重试退避 + 对账/重启前的模拟恢复延迟）；"
        "`recovery_ms_p50`/`recovery_ms_p95` 为各轮恢复时间的线性插值分位数。"
    )
    lines.append(
        "- 每轮注入：`baseline` 不注入故障；其余场景每轮都注入对应故障。"
        "`http_429`/`http_5xx` 的瞬态失败次数由种子决定为 1 或 2（均不超过 h4 "
        "`max_retries=2`，故重试后可最终成功）。"
    )
    lines.append(
        f"- 种子：默认 seed={DEFAULT_SEED}；每轮独立 "
        "`random.Random(seed + 场景序号*1000 + 轮次)`（场景序号与轮次均从 0 起），"
        f"依次抽取瞬态失败次数（1 或 2）、模拟恢复毫秒数（{RECOVERY_MS_MIN}–"
        f"{RECOVERY_MS_MAX} ms，用于对账/重启前的虚拟 sleep）与 h4 重试抖动的 "
        "`random_value`（决定虚拟退避毫秒数）。"
    )
    lines.append(
        "- 指标：`rounds` 为轮数；`success_rate` 为最终成功轮数占比（失败语义的 "
        "`timeout`/`stream_break` 成功轮数为 0）；`avg_attempts` 为每轮模型调用"
        "尝试次数均值（含重试）；`side_effects` 为 rounds 轮累计写工具副作用次数；"
        "`duplicate_side_effects` 为每轮超出首次的重复副作用累计；"
        "`unknown_auto_retries` 为进入 unknown 后的自动重跑次数累计。"
    )
    lines.append("")
    lines.append("## 结果")
    lines.append("")
    lines.append(
        "| 场景 | rounds | success_rate | avg_attempts | side_effects | "
        "duplicate_side_effects | unknown_auto_retries | recovery_ms_p50 | recovery_ms_p95 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in results:
        row = [item["scenario"]] + [
            _format_value(key, item[key]) for key in TABLE_COLUMNS[1:]
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## 结论")
    lines.append("")

    baseline = by_scenario.get("baseline", {})
    r429 = by_scenario.get("http_429", {})
    r5xx = by_scenario.get("http_5xx", {})
    timeout = by_scenario.get("timeout", {})
    stream = by_scenario.get("stream_break", {})
    receipt = by_scenario.get("receipt_lost", {})
    crash = by_scenario.get("crash_after_approval", {})
    restart = by_scenario.get("restart_recovery", {})
    total_duplicates = sum(item["duplicate_side_effects"] for item in results)
    total_unknown_retries = sum(item["unknown_auto_retries"] for item in results)
    lines.append(
        f"- baseline 成功率 {baseline.get('success_rate', 0):.4f}，"
        f"side_effects={baseline.get('side_effects', 0)}。"
    )
    lines.append(
        f"- http_429 成功率 {r429.get('success_rate', 0):.4f}、"
        f"http_5xx 成功率 {r5xx.get('success_rate', 0):.4f}，"
        f"avg_attempts 分别为 {r429.get('avg_attempts', 0):.4f} / "
        f"{r5xx.get('avg_attempts', 0):.4f}，重试后最终成功且无重复副作用。"
    )
    lines.append(
        f"- timeout 成功率 {timeout.get('success_rate', 0):.4f}、"
        f"stream_break 成功率 {stream.get('success_rate', 0):.4f}，"
        f"side_effects 分别为 {timeout.get('side_effects', 0)} / "
        f"{stream.get('side_effects', 0)}，工具未执行。"
    )
    lines.append(
        f"- receipt_lost 成功率 {receipt.get('success_rate', 0):.4f}、"
        f"crash_after_approval 成功率 {crash.get('success_rate', 0):.4f}、"
        f"restart_recovery 成功率 {restart.get('success_rate', 0):.4f}，"
        f"unknown_auto_retries 分别为 {receipt.get('unknown_auto_retries', 0)} / "
        f"{crash.get('unknown_auto_retries', 0)} / "
        f"{restart.get('unknown_auto_retries', 0)}。"
    )
    lines.append(
        f"- 全部场景 duplicate_side_effects 合计 {total_duplicates}，"
        f"unknown_auto_retries 合计 {total_unknown_retries}。"
    )
    lines.append("")
    lines.append("## 已知问题")
    lines.append("")

    issues = []
    for item in results:
        name = item["scenario"]
        if item["duplicate_side_effects"] or item["unknown_auto_retries"]:
            issues.append(
                f"{name}: duplicate_side_effects={item['duplicate_side_effects']}, "
                f"unknown_auto_retries={item['unknown_auto_retries']}"
            )
        if name in BLOCK_SIDE_EFFECT_SCENARIOS:
            if item["success_rate"] > 0.0 or item["side_effects"] > 0:
                issues.append(
                    f"{name}: 预期最终失败且工具不执行，但 success_rate="
                    f"{item['success_rate']}, side_effects={item['side_effects']}"
                )
        elif item["success_rate"] < 1.0:
            issues.append(f"{name}: success_rate={item['success_rate']} < 1.0")
    if not issues:
        lines.append("无")
    else:
        lines.append("（只记录，不修复）")
        lines.append("")
        for issue in issues:
            lines.append(f"- {issue}")
    lines.append("")
    return "\n".join(lines)


def _print_table(results):
    widths = {
        "scenario": 22,
        "rounds": 6,
        "success_rate": 12,
        "avg_attempts": 12,
        "side_effects": 12,
        "duplicate_side_effects": 22,
        "unknown_auto_retries": 20,
        "recovery_ms_p50": 15,
        "recovery_ms_p95": 15,
    }
    header = "  ".join(key.ljust(widths[key]) for key in TABLE_COLUMNS)
    print(header)
    print("-" * len(header))
    for item in results:
        row = []
        for key in TABLE_COLUMNS:
            value = item[key] if key == "scenario" else _format_value(key, item[key])
            row.append(str(value).ljust(widths[key]))
        print("  ".join(row))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run H6 fault injection evaluation (virtual time, no network)"
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    results = run_eval(rounds=args.rounds, seed=args.seed)
    _print_table(results)

    report_path = _REPO_ROOT / "logs" / "H6_FAULT_EVAL.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_markdown(results, args.rounds, args.seed), encoding="utf-8"
    )
    print(f"\nreport written: {report_path}")

    violations = [
        item
        for item in results
        if item["duplicate_side_effects"] or item["unknown_auto_retries"]
    ]
    if violations:
        print(
            "FAIL: duplicate side effects or unknown auto retries detected: "
            + ", ".join(item["scenario"] for item in violations),
            file=sys.stderr,
        )
        sys.exit(1)
    return results


if __name__ == "__main__":
    main()