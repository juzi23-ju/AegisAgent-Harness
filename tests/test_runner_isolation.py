"""Runner isolation tests: every run gets its own agent and cancellation scope.

``AegisAgentRunner`` must create a fresh agent per invocation so multiple
service workers never share agent state, session history or cancellation
tokens.  All agents here are local fakes; no real model/network call is made.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from aegis_agent.cancellation import CancellationToken
from aegis_agent.result import RunResult
from aegis_agent.service import (
    ExecutionService,
    AegisAgentRunner,
    RunCancelled,
    RunStatus,
)


@pytest.fixture
def run_dir():
    path = Path(tempfile.gettempdir()) / f"aegis-agent-runner-isolation-{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _wait_for(service, run_id, status, timeout=5.0):
    record = service.wait_for_terminal(run_id, timeout=timeout)
    assert record is not None
    assert record.status == status, f"expected {status}, got {record.status} ({record.error})"
    return record


def test_concurrent_runs_get_distinct_agent_instances(run_dir):
    created: list[object] = []
    lock = threading.Lock()
    # Both fake agents meet here: they can only both arrive if the two runs
    # execute concurrently on their own agent instances.
    barrier = threading.Barrier(2, timeout=5.0)

    class FakeAgent:
        def __init__(self):
            with lock:
                created.append(self)
            self.queries: list[str] = []

        def run(self, query, cancellation_token=None):
            self.queries.append(query)
            barrier.wait()
            return {"agent_id": id(self), "query": query}

    service = ExecutionService(
        run_dir / "runs.db",
        agent_factory=lambda: FakeAgent(),
        max_workers=2,
        cancel_wait=2.0,
    )
    try:
        first = service.submit("first")
        second = service.submit("second")
        first_done = _wait_for(service, first.id, RunStatus.succeeded)
        second_done = _wait_for(service, second.id, RunStatus.succeeded)
    finally:
        service.close()

    assert len(created) == 2
    assert len({id(agent) for agent in created}) == 2
    assert first_done.result["agent_id"] != second_done.result["agent_id"]
    assert first_done.result["query"] == "first"
    assert second_done.result["query"] == "second"
    assert sorted(q for agent in created for q in agent.queries) == ["first", "second"]


def test_cancelling_one_run_does_not_affect_concurrent_run(run_dir):
    agents: dict[str, object] = {}
    lock = threading.Lock()
    both_started = threading.Event()
    keep_release = threading.Event()

    class FakeAgent:
        def __init__(self):
            self.token: CancellationToken | None = None
            self.finished_without_cancel = False

        def run(self, query, cancellation_token=None):
            self.token = cancellation_token
            with lock:
                agents[query] = self
                started = len(agents)
            if started == 2:
                both_started.set()
            assert both_started.wait(5.0), "both runs should start concurrently"
            if query == "cancel-me":
                deadline = time.monotonic() + 5.0
                while not cancellation_token.cancelled and time.monotonic() < deadline:
                    time.sleep(0.005)
                if cancellation_token.cancelled:
                    raise RunCancelled(cancellation_token.reason or "cancelled")
                raise AssertionError("cancel-me run was never cancelled")
            # The peer must keep observing an un-cancelled token until released.
            while not keep_release.wait(0.005):
                if cancellation_token.cancelled:
                    raise AssertionError(
                        "cancelling one run cancelled the concurrent run's token"
                    )
            self.finished_without_cancel = not cancellation_token.cancelled
            return {"query": query, "still_ok": True}

    service = ExecutionService(
        run_dir / "runs.db",
        agent_factory=lambda: FakeAgent(),
        max_workers=2,
        cancel_wait=2.0,
    )
    try:
        cancel_id = service.submit("cancel-me").id
        keep_id = service.submit("keep-me").id
        assert both_started.wait(5.0)

        cancelled = service.cancel(
            cancel_id, reason="cancel only this run", wait_timeout=3.0
        )
        assert cancelled is not None
        assert cancelled.status is RunStatus.cancelled
        assert "cancel only this run" in (cancelled.error or "")

        keep_running = service.get(keep_id)
        assert keep_running is not None
        assert keep_running.status is RunStatus.running

        cancel_agent = agents["cancel-me"]
        keep_agent = agents["keep-me"]
        assert cancel_agent is not keep_agent
        assert cancel_agent.token is not keep_agent.token
        assert cancel_agent.token.cancelled is True
        assert keep_agent.token.cancelled is False

        keep_release.set()
        keep_done = _wait_for(service, keep_id, RunStatus.succeeded)
    finally:
        keep_release.set()
        service.close()

    assert keep_done.result == {"query": "keep-me", "still_ok": True}
    assert keep_agent.token.cancelled is False
    assert keep_agent.finished_without_cancel is True
    assert len(agents) == 2



def test_shutdown_does_not_cancel_persisted_success_during_worker_cleanup(run_dir, monkeypatch):
    committed = threading.Event()
    release = threading.Event()
    tokens = []

    class FakeAgent:
        def run(self, query, cancellation_token=None):
            tokens.append(cancellation_token)
            return {"query": query}

    service = ExecutionService(run_dir / "runs.db", agent_factory=FakeAgent)
    mark_succeeded = service.store.mark_succeeded

    def pause_after_commit(run_id, result):
        record = mark_succeeded(run_id, result)
        committed.set()
        assert release.wait(5.0)
        return record

    monkeypatch.setattr(service.store, "mark_succeeded", pause_after_commit)
    closer = threading.Thread(target=service.close)
    try:
        run_id = service.submit("finished").id
        assert committed.wait(5.0)
        assert service.get(run_id).status is RunStatus.succeeded
        closer.start()
        assert service._stop.wait(2.0)
        assert not tokens[0].wait(0.5), "shutdown cancelled an already successful run"
    finally:
        release.set()
        if closer.ident is not None:
            closer.join(5.0)
        service.close()
    assert not closer.is_alive()
    assert not tokens[0].cancelled


def test_runner_calls_factory_per_invocation_and_preserves_result_handling():
    created: list[object] = []

    class GeneratorAgent:
        def run(self, query, cancellation_token=None):
            return (chunk for chunk in (query, ":s", "tream"))

    class ResultAgent:
        def run(self, query, cancellation_token=None):
            return RunResult(content=f"done:{query}", trace_id="trace-1")

    factories = [GeneratorAgent, ResultAgent]

    def factory():
        agent = factories[len(created)]()
        created.append(agent)
        return agent

    runner = AegisAgentRunner(agent_factory=factory)
    token_one = CancellationToken(run_id="run-1")
    token_two = CancellationToken(run_id="run-2")

    streamed = runner({"query": "hello"}, token_one)
    structured = runner("world", token_two)

    assert len(created) == 2
    assert len({id(agent) for agent in created}) == 2
    assert streamed == "hello:stream"
    assert structured["content"] == "done:world"
    assert structured["trace_id"] == "trace-1"
    assert structured["error"] is None


def test_default_runner_creates_fresh_aegis_agent_per_call(monkeypatch):
    instances: list[object] = []

    class FakeAegisAgent:
        def __init__(self):
            instances.append(self)

        def run(self, query, cancellation_token=None):
            return f"{query}:{len(instances)}"

    monkeypatch.setattr("aegis_agent.core.AegisAgent", FakeAegisAgent)
    runner = AegisAgentRunner()
    token_one = CancellationToken(run_id="run-1")
    token_two = CancellationToken(run_id="run-2")

    first = runner("a", token_one)
    second = runner("b", token_two)

    assert len(instances) == 2
    assert len({id(instance) for instance in instances}) == 2
    assert first == "a:1"
    assert second == "b:2"