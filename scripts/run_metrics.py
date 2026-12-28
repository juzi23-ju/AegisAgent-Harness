"""Quantitative metrics for the AegisAgent Harness console.

Local loopback only: a fake OpenAI-compatible model server, temporary
databases, no real API key, no external network.

Metrics:
  1. fault injection pass rate (6 scenarios, honest pass/fail)
  2. concurrency consistency (20 tasks + 5 duplicate idempotency keys)
  3. evaluation success rate (12 deterministic cases)
  4. controlled-experiment summaries read from docs/experiments/*.json
     (existing results only; experiments are not rerun here)

Usage: python scripts/run_metrics.py [--out metrics-report.json]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
for _name in ("BAILIAN_API_KEY", "OPENAI_API_KEY", "AEGIS_MODEL", "AEGIS_BASE_URL"):
    os.environ.pop(_name, None)

from aegis_agent.core import AegisAgent  # noqa: E402
from aegis_agent.service import create_app  # noqa: E402
from aegis_agent.runtime import BudgetLimits  # noqa: E402
from aegis_agent.service.console import ConsoleRuntime  # noqa: E402

MODEL_NAME = "fake-model"
USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
SECRET = "metrics-test-secret"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def last_user(body) -> str:
    for message in reversed(body.get("messages", [])):
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def has_tool_message(body) -> bool:
    return any(m.get("role") == "tool" for m in body.get("messages", []))


def safe_calc(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("unsupported expression")

    return ev(tree)


class FakeModel:
    """Responder returns str | message dict | ('status', code)."""

    def __init__(self):
        self.responder = lambda body: "fake reply"
        self.delay = 0.0
        self.chat_count = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.rstrip("/") == "/v1/models":
                    self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                try:
                    body = json.loads(self.rfile.read(length).decode() or "{}")
                except ValueError:
                    body = {}
                if owner.delay:
                    time.sleep(owner.delay)
                with owner._lock:
                    owner.chat_count += 1
                response = owner.responder(body)
                if isinstance(response, tuple) and response and response[0] == "status":
                    self._send(response[1], {"error": {"message": "injected fault"}})
                    return
                message = dict(response) if isinstance(response, dict) else {"role": "assistant", "content": str(response)}
                message.setdefault("role", "assistant")
                message.setdefault("content", None)
                self._send(200, {
                    "id": "chatcmpl-metrics", "object": "chat.completion",
                    "created": int(time.time()), "model": MODEL_NAME,
                    "choices": [{"index": 0, "message": message,
                                 "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                    "usage": dict(USAGE),
                })

        return Handler


SIDE_EFFECTS: list = []


def charge_card(amount: int, currency: str):
    SIDE_EFFECTS.append({"amount": amount, "currency": currency})
    return {"charged": amount, "currency": currency}


charge_card.tool_info = {
    "tool_name": "charge_card",
    "tool_description": "Charge a customer card; side-effecting write tool.",
    "tool_params": [
        {"name": "amount", "type": "integer", "description": "amount", "required": True},
        {"name": "currency", "type": "string", "description": "currency", "required": True},
    ],
    "side_effect": "write",
}


def patch_make_agent():
    original = ConsoleRuntime.make_agent

    def patched(self, owner, agent_id, token):
        config = self.registry.get(owner, "agents", agent_id)
        model = self.registry.get(owner, "models", config["model_id"])
        agent = AegisAgent(
            name=config["name"], instructions=config["instructions"],
            model=model["model"], base_url=model["base_url"], api_key=model["api_key"],
            tools=[charge_card], auto_discover_skills=False,
            budget_limits=BudgetLimits(model_calls=config["model_calls"], tool_calls=config["tool_calls"],
                                       tokens=config["tokens"], seconds=config["seconds"]),
            session_store=self.registry.session_store(owner),
        )
        return agent, config

    ConsoleRuntime.make_agent = patched
    return original


def tool_call_message():
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_metrics_1", "type": "function",
        "function": {"name": "charge_card", "arguments": json.dumps({"amount": 100, "currency": "CNY"})},
    }]}


class Harness:
    def __init__(self, tmp: Path, name: str):
        from fastapi.testclient import TestClient

        self.app = create_app(tmp / name, console_runtime=True, approval_timeout=10.0)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def close(self):
        self.client.__exit__(None, None, None)

    def model(self, base_url):
        r = self.client.post("/platform/models", json={
            "name": "metrics-model", "model": MODEL_NAME, "base_url": base_url, "api_key": SECRET})
        assert r.status_code == 200, r.text
        return r.json()["id"]

    def agent(self, model_id, name="metrics-agent", **extra):
        payload = {"name": name, "model_id": model_id, "instructions": "metrics agent"}
        payload.update(extra)
        r = self.client.post("/platform/agents", json=payload)
        assert r.status_code == 200, r.text
        return r.json()["id"]

    def submit(self, payload):
        r = self.client.post("/platform/execute", json=payload)
        assert r.status_code == 202, r.text
        return r.json()["id"]

    def wait(self, run_id, timeout=30.0):
        record = self.app.state.service.wait_for_terminal(run_id, timeout=timeout)
        assert record is not None, f"run {run_id} not terminal in {timeout}s"
        return record

    def run_agent(self, agent_id, query="hello", key=None, timeout=30.0):
        run_id = self.submit({"query": query, "agent_id": agent_id,
                              "idempotency_key": key or f"metrics-{uuid4().hex}"})
        return run_id, self.wait(run_id, timeout)

    def decide_pending(self, decision, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            approvals = self.client.get("/platform/approvals").json()["approvals"]
            if approvals:
                pending = approvals[0]
                r = self.client.post(
                    f"/runs/{pending['run_id']}/approvals/{pending['approval_id']}",
                    json={"decision": decision, "reason": "metrics", "actor": "metrics"})
                assert r.status_code == 200, r.text
                return pending
            time.sleep(0.05)
        raise AssertionError("no pending approval appeared")


def scenario(name, passed, detail):
    return {"name": name, "passed": bool(passed), "detail": detail}


def fault_injection(fake: FakeModel, tmp: Path):
    results = []

    # 1. upstream 500 then 200, retry succeeds
    calls = {"n": 0}

    def flaky(body):
        calls["n"] += 1
        return ("status", 500) if calls["n"] == 1 else "retry-ok"

    fake.responder, fake.delay = flaky, 0.0
    h = Harness(tmp, "fault1.db")
    try:
        agent_id = h.agent(h.model(fake.base_url), max_retry=3)
        _, record = h.run_agent(agent_id)
        ok = record.status.value == "succeeded"
        results.append(scenario("上游500后重试成功", ok,
                                f"status={record.status.value}, model_calls={calls['n']}"))
    finally:
        h.close()

    # 2. connection refused -> failed, sanitized
    h = Harness(tmp, "fault2.db")
    try:
        agent_id = h.agent(h.model(f"http://127.0.0.1:{free_port()}/v1"), max_retry=1)
        _, record = h.run_agent(agent_id)
        error = record.error or ""
        ok = record.status.value == "failed" and SECRET not in error
        results.append(scenario("模型连接拒绝失败且脱敏", ok,
                                f"status={record.status.value}, error={error!r}（文案泛化）"))
    finally:
        h.close()

    # 3. duplicate idempotency key -> single run
    fake.responder = lambda body: "dup-ok"
    h = Harness(tmp, "fault3.db")
    try:
        agent_id = h.agent(h.model(fake.base_url))
        key = f"dup-{uuid4().hex}"
        first = h.submit({"query": "hi", "agent_id": agent_id, "idempotency_key": key})
        second = h.submit({"query": "hi", "agent_id": agent_id, "idempotency_key": key})
        record = h.wait(first)
        ok = first == second and record.status.value == "succeeded"
        results.append(scenario("重复提交幂等单run", ok, f"same_run={first == second}"))
    finally:
        h.close()

    # 4. approval rejected -> no side effect
    SIDE_EFFECTS.clear()
    fake.responder = lambda body: "done" if has_tool_message(body) else tool_call_message()
    original = patch_make_agent()
    h = Harness(tmp, "fault4.db")
    try:
        agent_id = h.agent(h.model(fake.base_url))
        run_id = h.submit({"query": "charge", "agent_id": agent_id,
                           "idempotency_key": f"metrics-{uuid4().hex}"})
        h.decide_pending("reject")
        record = h.wait(run_id)
        ok = not SIDE_EFFECTS and record.status.value != "succeeded"
        results.append(scenario("审批拒绝无副作用", ok,
                                f"status={record.status.value}, side_effects={len(SIDE_EFFECTS)}"))
    finally:
        h.close()
        ConsoleRuntime.make_agent = original

    # 5. budget: tokens=5 with tool call (known gap: no explicit budget error)
    SIDE_EFFECTS.clear()
    fake.responder = lambda body: "final-answer" if has_tool_message(body) else tool_call_message()
    original = patch_make_agent()
    h = Harness(tmp, "fault5.db")
    try:
        agent_id = h.agent(h.model(fake.base_url), tokens=5)
        run_id = h.submit({"query": "charge", "agent_id": agent_id,
                           "idempotency_key": f"metrics-{uuid4().hex}"})
        try:
            h.decide_pending("approve", timeout=5.0)
        except AssertionError:
            pass
        record = h.wait(run_id)
        result = record.to_dict().get("result") or {}
        content = result.get("content") if isinstance(result, dict) else ""
        text = f"{record.error or ''} {content or ''}".lower()
        explicit = any(word in text for word in ("budget", "预算", "token limit", "上限"))
        ok = explicit and record.status.value != "succeeded"
        results.append(scenario("预算上限明确拦截", ok,
                                f"status={record.status.value}, content={content!r}, "
                                f"side_effects={len(SIDE_EFFECTS)}"))
    finally:
        h.close()
        ConsoleRuntime.make_agent = original

    # 6. MCP unreachable: test ok=false, execution error should name MCP
    fake.responder = lambda body: "mcp-run"
    h = Harness(tmp, "fault6.db")
    try:
        model_id = h.model(fake.base_url)
        r = h.client.post("/platform/mcp", json={
            "name": "dead-mcp", "url": f"http://127.0.0.1:{free_port()}/mcp",
            "transport": "streamable-http", "api_key": SECRET})
        assert r.status_code == 200, r.text
        mcp_id = r.json()["id"]
        started = time.monotonic()
        test = h.client.post(f"/platform/mcp/{mcp_id}/test").json()
        test_seconds = time.monotonic() - started
        agent_id = h.agent(model_id, mcp_ids=[mcp_id])
        _, record = h.run_agent(agent_id, timeout=30.0)
        error = record.error or ""
        readable = "mcp" in error.lower()
        ok = test.get("ok") is False and record.status.value == "failed" and readable
        results.append(scenario("MCP不可达错误可读", ok,
                                f"test_ok={test.get('ok')}, test_seconds={test_seconds:.1f}, "
                                f"status={record.status.value}, error={error!r}"))
    finally:
        h.close()

    passed = sum(1 for item in results if item["passed"])
    return {"passed": passed, "total": len(results),
            "rate": passed / len(results) if results else 0.0, "scenarios": results}


def concurrency(fake: FakeModel, tmp: Path, tasks: int = 20, duplicates: int = 5):
    fake.responder = lambda body: "concurrent-ok"
    fake.delay = 0.05
    h = Harness(tmp, "concurrency.db")
    try:
        agent_id = h.agent(h.model(fake.base_url))
        dup_key = f"dup-{uuid4().hex}"
        jobs = [(f"task-{i}", f"metrics-{uuid4().hex}") for i in range(tasks)]
        jobs += [("dup", dup_key)] * duplicates
        latencies = []
        run_ids = []
        lock = threading.Lock()
        started = time.monotonic()

        def one(job):
            query, key = job
            begin = time.monotonic()
            run_id = h.submit({"query": query, "agent_id": agent_id, "idempotency_key": key})
            record = h.wait(run_id, timeout=60.0)
            with lock:
                run_ids.append(run_id)
                latencies.append((time.monotonic() - begin) * 1000)
            return record.status.value

        with ThreadPoolExecutor(max_workers=10) as pool:
            statuses = list(pool.map(one, jobs))
        total_ms = (time.monotonic() - started) * 1000
        unique = len(set(run_ids))
        expected_unique = tasks + 1
        all_terminal = all(s in ("succeeded", "failed", "cancelled", "unknown") for s in statuses)
        consistent = unique == expected_unique and all(s == "succeeded" for s in statuses)
        latencies.sort()

        def pct(p):
            index = min(len(latencies) - 1, int(round(p / 100 * (len(latencies) - 1))))
            return round(latencies[index], 1) if latencies else 0.0

        return {"tasks": tasks, "duplicates": duplicates, "unique_runs": unique,
                "all_terminal": all_terminal, "consistent": consistent,
                "p50_ms": pct(50), "p95_ms": pct(95), "total_ms": round(total_ms, 1)}
    finally:
        fake.delay = 0.0
        h.close()


EVAL_CASES = [
    ("calc-1", "CALC 12+30", "42", []),
    ("calc-2", "CALC 9*7", "63", []),
    ("calc-3", "CALC 100-37", "63", []),
    ("calc-4", "CALC 144/12", "12", []),
    ("text-1", "TEXT alpha", "alpha", []),
    ("text-2", "TEXT beta", "beta", []),
    ("text-3", "TEXT gamma", "gamma", []),
    ("text-4", "TEXT delta", "delta", []),
    ("tool-1", "TOOL charge", "charge-complete", ["charge_card"]),
    ("tool-2", "TOOL charge", "charge-complete", ["charge_card"]),
    ("tool-3", "TOOL charge", "charge-complete", ["charge_card"]),
    ("tool-4", "TOOL charge", "charge-complete", ["charge_card"]),
]


def eval_responder(body):
    last = last_user(body)
    if has_tool_message(body):
        return "charge-complete"
    if last.startswith("CALC "):
        value = safe_calc(last[5:].strip())
        return str(int(value)) if float(value).is_integer() else str(value)
    if last.startswith("TEXT "):
        return f"keyword {last[5:].strip()} here"
    if last.startswith("TOOL"):
        return tool_call_message()
    return "eval-ok"


def evaluation(fake: FakeModel, tmp: Path):
    fake.responder, fake.delay = eval_responder, 0.0
    SIDE_EFFECTS.clear()
    original = patch_make_agent()
    h = Harness(tmp, "evaluation.db")
    try:
        agent_id = h.agent(h.model(fake.base_url))
        r = h.client.post("/platform/evaluations", json={
            "name": "metrics-eval", "agent_id": agent_id,
            "cases": [{"name": name, "query": query, "expected": expected,
                       "expected_tools": tools} for name, query, expected, tools in EVAL_CASES]})
        assert r.status_code == 200, r.text
        run_id = h.submit({"mode": "evaluation", "evaluation_id": r.json()["id"],
                           "idempotency_key": f"metrics-{uuid4().hex}"})
        # auto-approve tool cases while the evaluation runs
        deadline = time.monotonic() + 60
        record = None
        while time.monotonic() < deadline:
            approvals = h.client.get("/platform/approvals").json()["approvals"]
            for pending in approvals:
                h.client.post(f"/runs/{pending['run_id']}/approvals/{pending['approval_id']}",
                              json={"decision": "approve", "reason": "metrics", "actor": "metrics"})
            current = h.client.get(f"/runs/{run_id}").json()
            if current["status"] in ("succeeded", "failed", "cancelled", "unknown"):
                record = h.wait(run_id, timeout=5.0)
                break
            time.sleep(0.1)
        assert record is not None, "evaluation did not finish"
        report = record.to_dict()["result"]
        total, passed = report["total"], report["passed"]
        return {"passed": passed, "total": total, "rate": passed / total if total else 0.0}
    finally:
        h.close()
        ConsoleRuntime.make_agent = original



def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_experiment_summaries(root: Path = ROOT) -> dict:
    """Summarize existing controlled-experiment JSONs without rerunning them.

    Missing/unreadable files yield {"available": False} for that experiment so
    the original three metric cards keep working unchanged.
    """
    exp = root / "docs" / "experiments"
    out = {}

    data = _read_json(exp / "concurrent-duplicate.json")
    if data:
        g = data["groups"]
        pick = lambda grp: {k: grp[k] for k in (
            "total_submissions", "unique_runs", "side_effects",
            "duplicate_side_effects", "latency_p50_ms", "latency_p95_ms")}
        out["concurrent_duplicate"] = {
            "available": True, "source": "docs/experiments/concurrent-duplicate.json",
            "parameters": {k: data["parameters"][k] for k in ("rounds", "concurrency", "seed")},
            "idempotency_on": pick(g["experiment"]),
            "ablation_baseline": pick(g["baseline"])}
    else:
        out["concurrent_duplicate"] = {"available": False}

    data = _read_json(exp / "sse-recovery.json")
    if data:
        agg = data["aggregates"]
        pick = lambda a: {"rounds": a["rounds"], "lost": a["lost"]["sum"],
                          "duplicates": a["duplicates"]["sum"],
                          "out_of_order": a["out_of_order"]["sum"],
                          "gap_events_recovered": a["gap_events_recovered"]["sum"]}
        out["sse_recovery"] = {
            "available": True, "source": "docs/experiments/sse-recovery.json",
            "parameters": data["parameters"],
            "no_cursor_replay": pick(agg["A"]), "cursor_resume": pick(agg["B"])}
    else:
        out["sse_recovery"] = {"available": False}

    data = _read_json(exp / "task-recovery-results.json")
    if data:
        overall = data["summary"]["overall"]
        pick = lambda o: {k: o[k] for k in (
            "rounds", "total_repeated_steps", "total_duplicate_side_effects",
            "correct_rate", "mean_recovery_ms")}
        out["task_recovery"] = {
            "available": True, "source": "docs/experiments/task-recovery-results.json",
            "mechanism_layer": "DAG task-level persistence (not a generic Agent checkpoint)",
            "parameters": {k: data["parameters"][k] for k in
                           ("n", "crash_points", "rounds_per_point", "lease_seconds")},
            "ablation_rerun_all": pick(overall["A"]),
            "persisted_resume": pick(overall["B"])}
    else:
        out["task_recovery"] = {"available": False}

    data = _read_json(exp / "collaboration_results.json")
    if data:
        overall = data["completed_aggregates"]["overall"]
        by_project = data["review_rounds"]["by_project"]
        out["multi_model_collaboration"] = {
            "available": True, "source": "docs/experiments/collaboration_results.json",
            "observational_only": True,
            "completed_samples": overall["sample_count"],
            "token_missing_rate": overall["token_missing_rate"],
            "review_rounds_total": sum(v["rounds_total"] for v in by_project.values()),
            "review_findings_total": sum(v["total_findings"] for v in by_project.values()),
            "review_p1_total": sum(v["p1"] for v in by_project.values()),
            "note": "No controlled single-agent baseline; no improvement percentage is claimed."}
    else:
        out["multi_model_collaboration"] = {"available": False}

    data = _read_json(exp / "concurrency-gradient.json")
    if data:
        pick = lambda g: {k: g[k] for k in (
            "concurrency", "submissions", "unique_idempotency_keys",
            "errors", "error_rate", "unique_runs", "side_effects", "submit_qps")}
        pick_same = lambda g: {k: g[k] for k in (
            "submissions", "unique_idempotency_keys", "errors", "error_rate",
            "unique_runs", "side_effects", "duplicate_side_effects",
            "returned_run_ids_consistent")}
        same = data["same_key_comparison"]
        out["concurrency_gradient"] = {
            "available": True,
            "source": "docs/experiments/concurrency-gradient.json",
            "parameters": {k: data["parameters"][k] for k in ("levels", "seed")},
            "gradient": [pick(g) for g in data["gradient"]],
            "same_key_comparison": {
                "concurrency": same["concurrency"],
                "same_key": pick_same(same["groups"]["same_key"]),
                "different_key": pick_same(same["groups"]["different_key"])}}
    else:
        out["concurrency_gradient"] = {"available": False}

    data = _read_json(exp / "multi-instance.json")
    if data:
        scenarios = data["scenarios"]
        pick = lambda s: {k: s[k] for k in (
            "processes", "total_submissions", "unique_idempotency_keys",
            "expected_unique_runs", "unique_runs", "side_effects",
            "duplicate_side_effects", "errors_count")}
        state = scenarios["state_consistency"]
        cold = scenarios["cold_start_race"]
        out["multi_instance"] = {
            "available": True,
            "source": "docs/experiments/multi-instance.json",
            "parameters": {k: data["parameters"][k] for k in
                           ("processes", "per_process", "cold_start_race_rounds")},
            "same_key": pick(scenarios["same_key"]),
            "different_keys": pick(scenarios["different_keys"]),
            "mixed": pick(scenarios["mixed"]),
            "state_consistency": {
                "runs_compared": state["runs_compared"],
                "mismatch_count": state["mismatch_count"],
                "consistent": state["consistent"]},
            "cold_start_race": {
                "rounds": cold["rounds"],
                "success_rounds": cold["success_rounds"],
                "failure_rounds": cold["failure_rounds"],
                "database_locked_failure_rounds": cold["database_locked_failure_rounds"],
                "failure_stage_round_counts": cold["failure_stage_round_counts"],
                "errors_count": cold["errors_count"]}}
    else:
        out["multi_instance"] = {"available": False}

    data = _read_json(exp / "sse-concurrent-recovery.json")
    if data:
        agg = data["aggregates"]
        pick = lambda a: {
            "subscribers_total": a["subscribers_total"],
            "subscribers_complete": a["subscribers_complete"],
            "all_complete": a["all_complete"],
            "lost": a["lost"]["sum"],
            "duplicates": a["duplicates"]["sum"],
            "out_of_order": a["out_of_order"]["sum"],
            "error_count": a["error_count"]}
        out["sse_concurrent_recovery"] = {
            "available": True,
            "source": "docs/experiments/sse-concurrent-recovery.json",
            "parameters": {k: data["parameters"][k] for k in
                           ("subscriber_tiers", "seed", "tick_total",
                            "breakpoint", "disconnect_ticks")},
            "cursor_resume": pick(agg["cursor"]),
            "no_cursor_replay": pick(agg["control"])}
    else:
        out["sse_concurrent_recovery"] = {"available": False}
    from scripts.benchmarks.reporting import load_runtime_summaries
    out.update(load_runtime_summaries(root))
    return out

def run_all(tasks: int = 20, duplicates: int = 5) -> dict:
    fake = FakeModel().start()
    try:
        with tempfile.TemporaryDirectory(prefix="aegis-agent-metrics-") as tmp:
            tmp_path = Path(tmp)
            return {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "fault_injection": fault_injection(fake, tmp_path),
                "concurrency": concurrency(fake, tmp_path, tasks, duplicates),
                "evaluation": evaluation(fake, tmp_path),
                "experiments": load_experiment_summaries(),
                "environment": {"python": platform.python_version(), "platform": platform.platform()},
            }
    finally:
        fake.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="write JSON report to this path")
    parser.add_argument("--merge-experiments", metavar="REPORT",
                        help="add experiment summaries to an existing report "
                             "without rerunning the three base metrics")
    args = parser.parse_args()
    if args.merge_experiments:
        path = Path(args.merge_experiments)
        report = json.loads(path.read_text(encoding="utf-8"))
        report["experiments"] = load_experiment_summaries()
        report["experiment_summaries_updated_at"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(json.dumps(report["experiments"], ensure_ascii=False, indent=2))
        return 0
    report = run_all()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
