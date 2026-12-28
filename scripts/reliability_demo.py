"""Run the local reliability demo with a simulated model and counter tool."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegis_agent import AegisAgent  # noqa: E402
from aegis_agent.service import create_app  # noqa: E402


def make_agent(increment):
    increment.tool_info = {
        "tool_name": "increment",
        "tool_description": "Increment the demo counter by one",
        "tool_params": [],
        "side_effect": "write",
    }
    agent = AegisAgent(
        model="demo-model", api_key="local-demo", base_url="http://127.0.0.1:9/v1",
        tools=[increment],
        auto_discover_skills=False,
    )
    tool_call = SimpleNamespace(
        id="demo-call", function=SimpleNamespace(name="increment", arguments="{}")
    )
    messages = iter((
        SimpleNamespace(content=None, tool_calls=[tool_call]),
        SimpleNamespace(content="Counter updated", tool_calls=None),
    ))

    def complete(**params):
        return SimpleNamespace(choices=[SimpleNamespace(message=next(messages))])

    agent.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=complete),
    ))
    return agent


def events(response):
    response.raise_for_status()
    frame = {}
    deadline = time.monotonic() + 10
    for line in response.iter_lines():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for the demo event stream")
        if not line:
            if "id" in frame:
                yield int(frame["id"]), frame["event"], json.loads(frame["data"])
            frame = {}
        elif line.startswith(("id:", "event:", "data:")):
            key, value = line.split(":", 1)
            frame[key] = value.lstrip()


def demonstrate(client, counter):
    request = dict(json={"input": "Increment the counter"},
                   headers={"Idempotency-Key": "demo-increment"})
    run_id = client.post("/runs", **request).raise_for_status().json()["id"]
    repeated_id = client.post("/runs", **request).raise_for_status().json()["id"]
    assert repeated_id == run_id
    print(f"Duplicate submission reused run {run_id}", flush=True)

    path = f"/runs/{run_id}"
    with client.stream("GET", f"{path}/events") as response:
        waiting = next((event for event in events(response)
                        if event[1] == "run.waiting_approval"), None)
    assert waiting is not None, "The run did not request approval"
    seq, _, data = waiting
    assert counter() == 0
    print(f"Disconnected at event {seq} (waiting for approval), counter = 0", flush=True)

    approval = f"{path}/approvals/{data['approval_id']}"
    decision = {"decision": "approve", "reason": "Demo counter increment"}
    first = client.post(approval, json=decision).raise_for_status().json()
    second = client.post(approval, json=decision).raise_for_status().json()
    assert first == second and first["status"] == "approved"

    with client.stream("GET", f"{path}/events", headers={"Last-Event-ID": str(seq)}) as response:
        resumed = list(events(response))
    assert resumed and resumed[-1][1] == "run.succeeded"
    assert [event[0] for event in resumed] == list(range(seq + 1, seq + 1 + len(resumed)))
    assert counter() == 1
    print("Reconnected with Last-Event-ID:", " -> ".join(event[1] for event in resumed))
    print("Repeated approval reused the decision, counter = 1")


def main():
    count = 0

    def increment():
        nonlocal count
        count += 1
        return {"count": count}

    token = uuid4().hex
    os.environ.update(AEGIS_SERVICE_TOKEN=token, AEGIS_SERVICE_TOKENS="",
                      AEGIS_SERVICE_SUBJECT="demo", AEGIS_REQUIRE_AUTH="1")
    with tempfile.TemporaryDirectory(prefix="aegis-reliability-") as directory:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            app = create_app(
                Path(directory) / "runs.db", agent_factory=lambda: make_agent(increment),
                approval_timeout=15.0, heartbeat_interval=2.0,
            )
            server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 10
                while not server.started and thread.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if not server.started:
                    raise RuntimeError("Demo server failed to start")
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                  headers={"Authorization": f"Bearer {token}"}, timeout=5) as client:
                    demonstrate(client, lambda: count)
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                if thread.is_alive():
                    raise RuntimeError("Demo server failed to stop")


if __name__ == "__main__":
    main()
