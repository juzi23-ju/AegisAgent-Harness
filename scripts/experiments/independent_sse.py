"""Compare SSE event queries for 32 distinct runs using the ASGI test client."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from aegis_agent.service import create_app
from aegis_agent.service.store import SQLiteRunStore

CLIENTS = 32
TICKS = 20


def trial(enabled):
    with TemporaryDirectory() as tmp, SQLiteRunStore(Path(tmp) / "runs.db") as store:
        runs = [store.create_run({"n": i})[0].id for i in range(CLIENTS)]
        app = create_app(store, start=False, sse_shared_reads=enabled)
        queries = 0

        def trace(sql):
            nonlocal queries
            if sql.upper().startswith("SELECT") and "FROM EVENTS" in sql.upper():
                queries += 1

        with TestClient(app) as client, ThreadPoolExecutor(CLIENTS) as pool:
            for run in runs:
                if not store.claim_run(run):
                    raise RuntimeError("Could not claim fixture run")
            store._conn.set_trace_callback(trace)
            barrier = threading.Barrier(CLIENTS + 1, timeout=15)

            def subscribe(run):
                barrier.wait()
                response = client.get(f"/runs/{run}/events")
                response.raise_for_status()
                return response.text

            futures = [pool.submit(subscribe, run) for run in runs]
            try:
                barrier.wait()
                time.sleep(0.25)
                for j in range(TICKS):
                    for i, run in enumerate(runs):
                        store.append_event(run, "custom.tick", {"marker": f"run{i:02}tick{j:02}"})
                    time.sleep(0.01)
            finally:
                for run in runs:
                    store.mark_succeeded(run, "done")

            for i, future in enumerate(futures):
                events = (json.loads(line[6:]) for line in future.result().splitlines()
                          if line.startswith("data: "))
                markers = [e["payload"]["marker"] for e in events if e["type"] == "custom.tick"]
                if markers != [f"run{i:02}tick{j:02}" for j in range(TICKS)]:
                    raise RuntimeError(f"Unexpected event sequence for subscriber {i}")
            if not queries:
                raise RuntimeError("No event queries captured")
            return {"shared": enabled, "queries": queries, "correct": len(futures)}


if __name__ == "__main__":
    print(json.dumps([trial(flag) for flag in (False, True, True, False, False, True)], indent=2))
