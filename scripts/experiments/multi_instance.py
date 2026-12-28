"""Experiment #73 D2: multi-instance idempotency and state consistency.

Two real OS processes (``multiprocessing`` spawn) each construct their own
``ExecutionService`` + ``SQLiteRunStore`` and point at the *same* temporary
SQLite database per scenario (WAL).  A deterministic fake runner is used; no
real model or network calls are made.

The main scenarios (``same_key`` / ``different_keys`` / ``mixed``) pre-create
their scenario database in the parent (construct + close ``SQLiteRunStore``
before spawning) to model a deployment where the DB already exists; worker
construction failures are retried a bounded number of times and counted.
``cold_start_race`` intentionally skips pre-initialisation and races two
processes constructing their services against a brand-new DB across multiple
rounds, recording lock failures and the failure stage as boundary evidence.

Side-effect counting is experiment-only: every actual invocation of the fake
runner atomically inserts one row into a shared per-scenario SQLite counter
table (``execution_events``), so executions can be verified across processes.
This is not a production counting mechanism.

Importable API: ``run_experiment(per_process=50, seed=20261223)`` returns the
result dict.  CLI prints JSON and optionally writes ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegis_agent.service import ExecutionService  # noqa: E402
from aegis_agent.service.store import SQLiteRunStore  # noqa: E402

DEFAULT_PER_PROCESS = 50
DEFAULT_SEED = 20261223
PROCESS_COUNT = 2
COLD_START_ROUNDS = 10
CONSTRUCT_MAX_RETRIES = 5
CONSTRUCT_RETRY_BACKOFF_SECONDS = 0.05
CONSTRUCT_RETRY_BACKOFF_MAX_SECONDS = 1.0
FAKE_AGENT_DELAY_SECONDS = 0.005
PAYLOAD: dict[str, Any] = {
    "experiment": "exp73-multi-instance",
    "payload": "same-payload",
}
TERMINAL_WAIT_TIMEOUT_SECONDS = 30.0
TERMINAL_POLL_INTERVAL_SECONDS = 0.001
START_BARRIER_TIMEOUT_SECONDS = 30.0
PHASE_TIMEOUT_SECONDS = 60.0
JOIN_TIMEOUT_SECONDS = 15.0
WORKER_POLL_INTERVAL_SECONDS = 0.005
SHARED_KEY_TEMPLATE = "exp73-same-key-seed{seed}"


def _canonical_payload(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _payload_digest(payload: Any, seed: int) -> str:
    raw = f"{seed}:{_canonical_payload(payload)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CrossProcessSideEffectCounter:
    """Experiment-side cross-process side-effect counter (shared SQLite table).

    每次 FakeAgent 实际执行都会向独立计数表的 ``execution_events`` 表原子
    INSERT 一行（等价 +1），用于跨进程核对副作用次数；这是实验侧计数手段，
    不是生产代码的一部分。
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

    @staticmethod
    def initialize(db_path: str | Path) -> None:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS execution_events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "pid INTEGER NOT NULL, "
                "input_digest TEXT, "
                "created_ns INTEGER NOT NULL)"
            )
            conn.commit()
        finally:
            conn.close()

    def record(self, input_digest: str) -> None:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute(
                "INSERT INTO execution_events(pid, input_digest, created_ns) "
                "VALUES (?, ?, ?)",
                (os.getpid(), input_digest, time.time_ns()),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def count(db_path: str | Path) -> int:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            row = conn.execute(
                "SELECT COUNT(*) FROM execution_events"
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    @staticmethod
    def count_by_pid(db_path: str | Path) -> dict[str, int]:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            rows = conn.execute(
                "SELECT pid, COUNT(*) FROM execution_events "
                "GROUP BY pid ORDER BY pid"
            ).fetchall()
            return {str(pid): int(count) for pid, count in rows}
        finally:
            conn.close()


class FakeAgent:
    """Deterministic fake runner with cross-process side-effect counting."""

    def __init__(
            self,
            seed: int,
            counter_db_path: str | Path,
            delay_seconds: float = FAKE_AGENT_DELAY_SECONDS,
    ) -> None:
        self.seed = int(seed)
        self.counter = CrossProcessSideEffectCounter(counter_db_path)
        self.delay_seconds = float(delay_seconds)

    def __call__(self, input_value: Any, cancellation_token: Any) -> dict[str, Any]:
        digest = _payload_digest(input_value, self.seed)
        # 实验侧计数手段：每次实际执行原子 +1 行（跨进程共享 SQLite 计数表）。
        self.counter.record(digest)
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return {
            "content": f"exp73:{digest[:16]}",
            "payload_digest": digest,
            "seed": self.seed,
        }


def _status_value(status: Any) -> str:
    value = getattr(status, "value", None)
    if isinstance(value, str):
        return value
    return str(status)


def _extract_content(record: Any) -> str | None:
    if record is None:
        return None
    result = getattr(record, "result", None)
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, str):
            return content
    return None


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return repr(value)


def _record_snapshot(record: Any) -> dict[str, Any]:
    if record is None:
        return {
            "exists": False,
            "id": None,
            "status": "missing",
            "content": None,
            "result": None,
        }
    result = getattr(record, "result", None)
    return {
        "exists": True,
        "id": _jsonable(getattr(record, "id", None)),
        "status": _status_value(getattr(record, "status", None)),
        "content": _extract_content(record),
        "result": _jsonable(result),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile: rank = ceil(p/100 * n), 1-based."""

    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    index = min(len(ordered) - 1, rank - 1)
    return ordered[index]


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so the polling parent never reads a partial file."""

    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_path, path)


def _read_json_file(path: Path) -> Any:
    # Windows may briefly deny reads on newly written files (scanner/indexer);
    # retry PermissionError for a short bounded window.
    deadline = time.monotonic() + 2.0
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _wait_for_path(path: Path, timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {description}: {path}")
        time.sleep(WORKER_POLL_INTERVAL_SECONDS)


def _shared_key(seed: int) -> str:
    return SHARED_KEY_TEMPLATE.format(seed=seed)


def _build_tasks(
        scenario: str,
        process_index: int,
        per_process: int,
        seed: int,
) -> list[dict[str, Any]]:
    shared_key = _shared_key(seed)
    tasks: list[dict[str, Any]] = []
    if scenario == "same_key":
        for index in range(per_process):
            tasks.append(
                {"key": shared_key, "kind": "same_key", "submission_index": index}
            )
    elif scenario == "different_keys":
        for index in range(per_process):
            tasks.append(
                {
                    "key": f"exp73-diff-p{process_index}-i{index}-seed{seed}",
                    "kind": "unique_key",
                    "submission_index": index,
                }
            )
    elif scenario == "mixed":
        # 同键提交总数 = per_process，两进程各半；不同键提交总数 = per_process。
        if process_index == 0:
            shared_count = (per_process + 1) // 2
        else:
            shared_count = per_process // 2
        unique_count = per_process - shared_count
        index = 0
        for _ in range(shared_count):
            tasks.append(
                {"key": shared_key, "kind": "same_key", "submission_index": index}
            )
            index += 1
        for unique_index in range(unique_count):
            tasks.append(
                {
                    "key": (
                        f"exp73-mixed-p{process_index}-"
                        f"u{unique_index}-seed{seed}"
                    ),
                    "kind": "unique_key",
                    "submission_index": index,
                }
            )
            index += 1
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    return tasks


def _is_database_locked(error: Any) -> bool:
    return isinstance(error, str) and "database is locked" in error.lower()


def _preinitialize_store_db(db_path: str | Path) -> None:
    """Create schema + WAL once in the parent to model a pre-existing DB."""

    store = SQLiteRunStore(db_path)
    store.close()


def _construct_service_with_retries(
        spec: dict[str, Any],
) -> tuple[ExecutionService, int, list[str]]:
    """Construct ExecutionService with bounded retries and explicit counting."""

    per_process = int(spec["per_process"])
    retries = 0
    retry_errors: list[str] = []
    while True:
        try:
            agent = FakeAgent(
                seed=int(spec["seed"]),
                counter_db_path=spec["counter_db_path"],
                delay_seconds=float(spec["delay_seconds"]),
            )
            service = ExecutionService(
                spec["db_path"],
                runner=agent,
                max_workers=per_process,
                # Active-run limit is checked against the shared SQLite DB
                # state, so each instance must admit the other instance's
                # submissions too (otherwise RunLimitExceededError is an
                # experiment-configuration artifact, not a consistency bug).
                max_active_runs=PROCESS_COUNT * per_process,
                max_queued_runs=max(64, per_process * 4),
            )
            return service, retries, retry_errors
        except Exception as exc:  # noqa: BLE001 - retried a bounded number of times
            error_text = f"{type(exc).__name__}: {exc}"
            if retries >= CONSTRUCT_MAX_RETRIES:
                all_errors = retry_errors + [error_text]
                raise RuntimeError(
                    "service construction failed after "
                    f"{retries + 1} attempts (construct_retries={retries}): "
                    f"{all_errors}"
                ) from exc
            delay = min(
                CONSTRUCT_RETRY_BACKOFF_SECONDS * (2 ** retries),
                CONSTRUCT_RETRY_BACKOFF_MAX_SECONDS,
            )
            retry_errors.append(error_text)
            retries += 1
            time.sleep(delay)


def _worker_main(spec: dict[str, Any]) -> None:
    """Top-level spawn worker: one ExecutionService instance per OS process.

    Parent/worker coordination uses temp JSON files instead of
    ``multiprocessing.Pipe``/``Queue`` because the sandbox blocks Windows
    named pipes; the worker is still a real spawned OS process sharing the
    scenario SQLite database.
    """

    scenario = spec["scenario"]
    process_index = int(spec["process_index"])
    work_root = Path(spec["work_root"])
    error_path = work_root / f"{scenario}_p{process_index}_error.json"
    service: ExecutionService | None = None
    try:
        per_process = int(spec["per_process"])
        seed = int(spec["seed"])
        payload = spec["payload"]
        service, construct_retries, construct_retry_errors = (
            _construct_service_with_retries(spec)
        )

        ready_path = work_root / f"{scenario}_p{process_index}_ready.json"
        _atomic_write_json(
            ready_path,
            {
                "process_index": process_index,
                "pid": os.getpid(),
                "construct_retries": construct_retries,
                "construct_retry_errors": construct_retry_errors,
            },
        )
        _wait_for_path(
            work_root / f"{scenario}_go.json",
            START_BARRIER_TIMEOUT_SECONDS,
            f"{scenario} go signal",
        )

        tasks = _build_tasks(scenario, process_index, per_process, seed)
        thread_barrier = threading.Barrier(len(tasks)) if tasks else None

        def submit_once(task: dict[str, Any]) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                if thread_barrier is not None:
                    thread_barrier.wait(timeout=START_BARRIER_TIMEOUT_SECONDS)
                record = service.submit(payload, idempotency_key=task["key"])
                final = service.wait_for_terminal(
                    record.id,
                    timeout=TERMINAL_WAIT_TIMEOUT_SECONDS,
                    poll_interval=TERMINAL_POLL_INTERVAL_SECONDS,
                )
                ended = time.perf_counter()
                result = getattr(final, "result", None) if final is not None else None
                return {
                    "process_index": process_index,
                    "submission_index": task["submission_index"],
                    "kind": task["kind"],
                    "key": task["key"],
                    "run_id": getattr(record, "id", None),
                    "status": (
                        _status_value(final.status)
                        if final is not None
                        else "missing"
                    ),
                    "content": _extract_content(final),
                    "payload_digest": (
                        result.get("payload_digest")
                        if isinstance(result, dict)
                        else None
                    ),
                    "seed": (
                        result.get("seed") if isinstance(result, dict) else None
                    ),
                    "latency_ms": (ended - started) * 1000.0,
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001 - recorded as raw data
                ended = time.perf_counter()
                return {
                    "process_index": process_index,
                    "submission_index": task["submission_index"],
                    "kind": task["kind"],
                    "key": task["key"],
                    "run_id": None,
                    "status": "error",
                    "content": None,
                    "payload_digest": None,
                    "seed": None,
                    "latency_ms": (ended - started) * 1000.0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if tasks:
            with ThreadPoolExecutor(
                    max_workers=len(tasks),
                    thread_name_prefix=f"exp73-{scenario}-p{process_index}",
            ) as pool:
                futures = [pool.submit(submit_once, task) for task in tasks]
                submission_results = [future.result() for future in futures]
        else:
            submission_results = []

        submitted_path = (
            work_root / f"{scenario}_p{process_index}_submitted.json"
        )
        _atomic_write_json(
            submitted_path,
            {
                "phase": "submitted",
                "process_index": process_index,
                "pid": os.getpid(),
                "construct_retries": construct_retries,
                "construct_retry_errors": construct_retry_errors,
                "submission_results": submission_results,
            },
        )

        if scenario == "same_key":
            verify_request_path = work_root / f"{scenario}_verify_request.json"
            _wait_for_path(
                verify_request_path,
                PHASE_TIMEOUT_SECONDS,
                f"{scenario} verify request",
            )
            request = _read_json_file(verify_request_path)
            reads: dict[str, Any] = {}
            for run_id in request.get("run_ids", []):
                try:
                    reads[run_id] = _record_snapshot(service.get(run_id))
                except Exception as exc:  # noqa: BLE001
                    reads[run_id] = {
                        "read_error": f"{type(exc).__name__}: {exc}"
                    }
            verified_path = (
                work_root / f"{scenario}_p{process_index}_verified.json"
            )
            _atomic_write_json(
                verified_path,
                {
                    "phase": "verified",
                    "process_index": process_index,
                    "pid": os.getpid(),
                    "runs": reads,
                },
            )
    except BaseException as exc:  # noqa: BLE001 - propagate to parent
        try:
            _atomic_write_json(
                error_path,
                {
                    "process_index": spec.get("process_index"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        except Exception:
            pass
    finally:
        if service is not None:
            try:
                service.close()
            except Exception:
                pass


def _cold_start_worker_main(spec: dict[str, Any]) -> None:
    """Cold-start race worker: no DB pre-init, no construct retry."""

    phase_prefix = spec["phase_prefix"]
    process_index = int(spec["process_index"])
    work_root = Path(spec["work_root"])
    error_path = work_root / f"{phase_prefix}_p{process_index}_error.json"
    service: ExecutionService | None = None
    try:
        _atomic_write_json(
            work_root / f"{phase_prefix}_p{process_index}_preready.json",
            {"process_index": process_index, "pid": os.getpid()},
        )
        _wait_for_path(
            work_root / f"{phase_prefix}_go.json",
            START_BARRIER_TIMEOUT_SECONDS,
            f"{phase_prefix} go signal",
        )

        per_process = int(spec["per_process"])
        seed = int(spec["seed"])
        payload = spec["payload"]
        construct_ok = True
        construct_error: str | None = None
        try:
            agent = FakeAgent(
                seed=seed,
                counter_db_path=spec["counter_db_path"],
                delay_seconds=float(spec["delay_seconds"]),
            )
            service = ExecutionService(
                spec["db_path"],
                runner=agent,
                max_workers=per_process,
                max_active_runs=PROCESS_COUNT,
                max_queued_runs=max(64, per_process * 4),
            )
        except Exception as exc:  # noqa: BLE001 - recorded as race evidence
            construct_ok = False
            construct_error = f"{type(exc).__name__}: {exc}"

        submit_ok = False
        submit_error: str | None = None
        run_id = None
        status = None
        if construct_ok and service is not None:
            try:
                record = service.submit(
                    payload, idempotency_key=_shared_key(seed)
                )
                run_id = getattr(record, "id", None)
                final = service.wait_for_terminal(
                    run_id,
                    timeout=TERMINAL_WAIT_TIMEOUT_SECONDS,
                    poll_interval=TERMINAL_POLL_INTERVAL_SECONDS,
                )
                if final is None:
                    raise RuntimeError("wait_for_terminal returned None")
                status = _status_value(final.status)
                submit_ok = True
            except Exception as exc:  # noqa: BLE001 - recorded as race evidence
                submit_error = f"{type(exc).__name__}: {exc}"

        failure_stage: str | None = None
        if not construct_ok:
            failure_stage = "construct"
        elif not submit_ok:
            failure_stage = "submit"

        _atomic_write_json(
            work_root / f"{phase_prefix}_p{process_index}_result.json",
            {
                "process_index": process_index,
                "pid": os.getpid(),
                "construct_ok": construct_ok,
                "construct_error": construct_error,
                "submit_ok": submit_ok,
                "submit_error": submit_error,
                "failure_stage": failure_stage,
                "run_id": run_id,
                "status": status,
                "error": construct_error or submit_error,
            },
        )
    except BaseException as exc:  # noqa: BLE001 - propagate to parent
        try:
            _atomic_write_json(
                error_path,
                {
                    "process_index": spec.get("process_index"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        except Exception:
            pass
    finally:
        if service is not None:
            try:
                service.close()
            except Exception:
                pass


def _terminate_processes(processes: list[Any]) -> None:
    for process in processes:
        if process.is_alive():
            try:
                process.terminate()
            except Exception:
                pass
    for process in processes:
        try:
            process.join(timeout=5.0)
        except Exception:
            pass
        if process.is_alive():
            try:
                process.kill()
            except Exception:
                pass
            try:
                process.join(timeout=2.0)
            except Exception:
                pass


def _collect_worker_files(
        work_root: Path,
        scenario: str,
        suffix: str,
        processes: list[Any],
        timeout: float,
        label: str,
) -> list[dict[str, Any]]:
    paths = [
        work_root / f"{scenario}_p{index}_{suffix}.json"
        for index in range(PROCESS_COUNT)
    ]
    error_paths = [
        work_root / f"{scenario}_p{index}_error.json"
        for index in range(PROCESS_COUNT)
    ]
    results: dict[int, Any] = {}
    pending = set(range(PROCESS_COUNT))
    deadline = time.monotonic() + timeout
    while pending:
        for index in sorted(pending):
            if error_paths[index].exists():
                try:
                    error_data = _read_json_file(error_paths[index])
                except Exception as exc:  # noqa: BLE001
                    error_data = {
                        "error": f"unreadable error file: {exc}",
                        "traceback": "",
                    }
                raise RuntimeError(
                    f"{label} worker {index} failed: "
                    f"{error_data.get('error')}\n"
                    f"{error_data.get('traceback', '')}"
                )
        for index in sorted(pending):
            if paths[index].exists():
                try:
                    results[index] = _read_json_file(paths[index])
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"{label} worker {index} unreadable output: {exc}"
                    ) from exc
                pending.discard(index)
        if not pending:
            break
        for index in sorted(pending):
            if not processes[index].is_alive():
                if error_paths[index].exists():
                    error_data = _read_json_file(error_paths[index])
                    raise RuntimeError(
                        f"{label} worker {index} failed: "
                        f"{error_data.get('error')}\n"
                        f"{error_data.get('traceback', '')}"
                    )
                if paths[index].exists():
                    results[index] = _read_json_file(paths[index])
                    pending.discard(index)
                    continue
                raise RuntimeError(
                    f"{label} worker {index} exited without output "
                    f"(exitcode={processes[index].exitcode})"
                )
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{label}: timed out waiting for workers")
            time.sleep(WORKER_POLL_INTERVAL_SECONDS)
    return [results[index] for index in range(PROCESS_COUNT)]


def _build_state_consistency(
        run_ids: list[str],
        verified_messages: list[dict[str, Any]],
        submitted_messages: list[dict[str, Any]],
) -> dict[str, Any]:
    reads_by_process: dict[int, dict[str, Any]] = {}
    pids_by_process: dict[int, int | None] = {}
    for message in verified_messages:
        index = int(message["process_index"])
        reads_by_process[index] = message.get("runs", {})
        pids_by_process[index] = message.get("pid")
    for message in submitted_messages:
        index = int(message["process_index"])
        pids_by_process.setdefault(index, message.get("pid"))

    fields = ["exists", "id", "status", "content", "result"]
    mismatches: list[dict[str, Any]] = []
    compared_runs = sorted(run_ids)
    for run_id in compared_runs:
        snap0 = reads_by_process.get(0, {}).get(run_id)
        snap1 = reads_by_process.get(1, {}).get(run_id)
        if snap0 is None or snap1 is None:
            mismatches.append(
                {
                    "run_id": run_id,
                    "field": "snapshot_presence",
                    "process_0": snap0 is not None,
                    "process_1": snap1 is not None,
                }
            )
            continue
        for field in fields:
            if snap0.get(field) != snap1.get(field):
                mismatches.append(
                    {
                        "run_id": run_id,
                        "field": field,
                        "process_0": snap0.get(field),
                        "process_1": snap1.get(field),
                    }
                )
    return {
        "source_scenario": "same_key",
        "run_ids_checked": compared_runs,
        "fields_compared": fields,
        "runs_compared": len(compared_runs),
        "reads_by_process": [
            {
                "process_index": index,
                "pid": pids_by_process.get(index),
                "runs": reads_by_process.get(index, {}),
            }
            for index in sorted(reads_by_process)
        ],
        "mismatches": mismatches,
        "mismatch_count": len(mismatches),
        "consistent": len(mismatches) == 0 and len(compared_runs) > 0,
    }


def _summarize_scenario(
        scenario: str,
        description: str,
        per_process: int,
        expected_unique_runs: int,
        submitted_messages: list[dict[str, Any]],
        side_effects: int,
        side_effects_by_pid: dict[str, int],
        elapsed_ms: float,
        db_preinitialized: bool = True,
) -> dict[str, Any]:
    all_results = [
        result
        for message in submitted_messages
        for result in message["submission_results"]
    ]
    total_submissions = len(all_results)
    returned_ids = [
        result["run_id"]
        for result in all_results
        if result["run_id"] is not None
    ]
    unique_ids = sorted(set(returned_ids))
    unique_keys = {result["key"] for result in all_results}
    errors = [result for result in all_results if result["error"] is not None]
    error_samples = [
        {
            "process_index": result["process_index"],
            "submission_index": result["submission_index"],
            "kind": result["kind"],
            "key": result["key"],
            "error": result["error"],
        }
        for result in errors[:20]
    ]
    construct_retries = sum(
        int(message.get("construct_retries", 0))
        for message in submitted_messages
    )
    construct_retry_errors = [
        f"p{message.get('process_index')}: {error}"
        for message in submitted_messages
        for error in message.get("construct_retry_errors", [])
    ]
    statuses = Counter(result["status"] for result in all_results)

    p0_ids = {
        result["run_id"]
        for result in submitted_messages[0]["submission_results"]
        if result["run_id"] is not None
    }
    p1_ids = {
        result["run_id"]
        for result in submitted_messages[1]["submission_results"]
        if result["run_id"] is not None
    }

    run_observations: dict[str, list[tuple[Any, ...]]] = {}
    for result in all_results:
        run_id = result["run_id"]
        if run_id is None:
            continue
        run_observations.setdefault(run_id, []).append(
            (
                result["status"],
                result["content"],
                result["payload_digest"],
                result["seed"],
            )
        )
    inconsistent_run_ids = sorted(
        run_id
        for run_id, observations in run_observations.items()
        if len(set(observations)) > 1
    )
    terminal_run_statuses: Counter[str] = Counter()
    for observations in run_observations.values():
        terminal_run_statuses[observations[-1][0]] += 1

    contents = [result["content"] for result in all_results]
    distinct_contents = sorted(
        str(content) for content in set(contents) if content is not None
    )
    latencies = [result["latency_ms"] for result in all_results]
    p50 = _percentile(latencies, 50.0)
    p95 = _percentile(latencies, 95.0)

    per_process_summary: list[dict[str, Any]] = []
    for message in submitted_messages:
        index = int(message["process_index"])
        pid = int(message["pid"])
        results = message["submission_results"]
        process_returned = [
            result["run_id"]
            for result in results
            if result["run_id"] is not None
        ]
        per_process_summary.append(
            {
                "process_index": index,
                "pid": pid,
                "submissions": len(results),
                "same_key_submissions": sum(
                    1 for result in results if result["kind"] == "same_key"
                ),
                "unique_key_submissions": sum(
                    1 for result in results if result["kind"] == "unique_key"
                ),
                "returned_run_ids_count": len(process_returned),
                "distinct_returned_run_ids": sorted(set(process_returned)),
                "statuses": dict(
                    sorted(
                        Counter(
                            result["status"] for result in results
                        ).items()
                    )
                ),
                "errors_count": sum(
                    1 for result in results if result["error"] is not None
                ),
                "construct_retries": int(
                    message.get("construct_retries", 0)
                ),
                "side_effects": side_effects_by_pid.get(str(pid), 0),
            }
        )

    return {
        "scenario": scenario,
        "description": description,
        "processes": PROCESS_COUNT,
        "submissions_per_process": per_process,
        "total_submissions": total_submissions,
        "unique_idempotency_keys": len(unique_keys),
        "expected_unique_runs": expected_unique_runs,
        "unique_runs": len(unique_ids),
        "unique_runs_matches_expected": len(unique_ids) == expected_unique_runs,
        "unique_run_ids": unique_ids,
        "side_effects": side_effects,
        "side_effects_by_pid": side_effects_by_pid,
        "duplicate_side_effects": max(0, side_effects - expected_unique_runs),
        "missing_side_effects": max(0, expected_unique_runs - side_effects),
        "errors_count": len(errors),
        "error_samples": error_samples,
        "error_messages": [
            f"p{result['process_index']}#{result['submission_index']}: "
            f"{result['error']}"
            for result in errors[:10]
        ],
        "error_types": dict(
            sorted(Counter(result["error"] for result in errors).items())
        ),
        "construct_retries": construct_retries,
        "construct_retry_errors": construct_retry_errors,
        "db_preinitialized": db_preinitialized,
        "submission_statuses": dict(sorted(statuses.items())),
        "unique_run_statuses": dict(sorted(terminal_run_statuses.items())),
        "returned_run_ids_count": len(returned_ids),
        "all_submissions_returned_run_id": (
            len(returned_ids) == total_submissions
        ),
        "distinct_returned_run_ids": len(unique_ids),
        "returned_run_ids_consistent": (
            total_submissions > 0
            and len(returned_ids) == total_submissions
            and len(unique_ids) == 1
        ),
        "run_id_overlap_between_processes": len(p0_ids & p1_ids),
        "run_state_inconsistencies": len(inconsistent_run_ids),
        "run_state_inconsistent_run_ids": inconsistent_run_ids,
        "distinct_contents": len(distinct_contents),
        "sample_content": (
            distinct_contents[0] if len(distinct_contents) == 1 else None
        ),
        "content_consistent_across_submissions": (
            total_submissions > 0
            and None not in contents
            and len(distinct_contents) == 1
        ),
        "latency_p50_ms": round(p50, 3) if p50 is not None else None,
        "latency_p95_ms": round(p95, 3) if p95 is not None else None,
        "elapsed_ms": round(elapsed_ms, 3),
        "per_process": per_process_summary,
    }


def _run_scenario(
        scenario: str,
        description: str,
        expected_unique_runs: int,
        per_process: int,
        seed: int,
        payload: dict[str, Any],
        work_root: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    started = time.perf_counter()
    db_path = work_root / f"{scenario}.sqlite3"
    counter_db_path = work_root / f"{scenario}_side_effects.sqlite3"
    CrossProcessSideEffectCounter.initialize(counter_db_path)
    _preinitialize_store_db(db_path)

    ctx = multiprocessing.get_context("spawn")
    processes: list[Any] = []
    try:
        for process_index in range(PROCESS_COUNT):
            spec = {
                "scenario": scenario,
                "process_index": process_index,
                "db_path": str(db_path),
                "counter_db_path": str(counter_db_path),
                "work_root": str(work_root),
                "per_process": per_process,
                "seed": seed,
                "payload": payload,
                "delay_seconds": FAKE_AGENT_DELAY_SECONDS,
            }
            process = ctx.Process(
                target=_worker_main,
                args=(spec,),
                name=f"exp73-{scenario}-p{process_index}",
            )
            process.start()
            processes.append(process)

        # Wait until both services are constructed, then release both together.
        _collect_worker_files(
            work_root,
            scenario,
            "ready",
            processes,
            START_BARRIER_TIMEOUT_SECONDS,
            f"{scenario} ready",
        )
        _atomic_write_json(
            work_root / f"{scenario}_go.json",
            {"scenario": scenario, "released_ns": time.time_ns()},
        )
        submitted_messages = _collect_worker_files(
            work_root,
            scenario,
            "submitted",
            processes,
            PHASE_TIMEOUT_SECONDS,
            f"{scenario} submit",
        )

        state_consistency: dict[str, Any] | None = None
        if scenario == "same_key":
            all_results = [
                result
                for message in submitted_messages
                for result in message["submission_results"]
            ]
            run_ids = sorted(
                {
                    result["run_id"]
                    for result in all_results
                    if result["run_id"] is not None
                }
            )
            _atomic_write_json(
                work_root / f"{scenario}_verify_request.json",
                {"run_ids": run_ids},
            )
            verified_messages = _collect_worker_files(
                work_root,
                scenario,
                "verified",
                processes,
                PHASE_TIMEOUT_SECONDS,
                f"{scenario} verify",
            )
            state_consistency = _build_state_consistency(
                run_ids, verified_messages, submitted_messages
            )

        for process in processes:
            process.join(timeout=JOIN_TIMEOUT_SECONDS)
            if process.is_alive():
                raise TimeoutError(
                    f"{scenario} worker {process.name} did not exit after output"
                )
    except Exception:
        _terminate_processes(processes)
        raise

    side_effects = CrossProcessSideEffectCounter.count(counter_db_path)
    side_effects_by_pid = CrossProcessSideEffectCounter.count_by_pid(
        counter_db_path
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary = _summarize_scenario(
        scenario=scenario,
        description=description,
        per_process=per_process,
        expected_unique_runs=expected_unique_runs,
        submitted_messages=submitted_messages,
        side_effects=side_effects,
        side_effects_by_pid=side_effects_by_pid,
        elapsed_ms=elapsed_ms,
        db_preinitialized=True,
    )
    return summary, state_consistency


def _run_cold_start_race(
        rounds: int,
        seed: int,
        payload: dict[str, Any],
        work_root: Path,
) -> dict[str, Any]:
    """Race two processes constructing services on brand-new DBs per round.

    No DB pre-initialisation and no construction retry: this records the real
    cold-start boundary (success/failure rounds, lock failures, failure stage).
    """

    started = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    round_details: list[dict[str, Any]] = []
    for round_index in range(rounds):
        phase_prefix = f"cold_start_race_r{round_index}"
        db_path = work_root / f"cold_start_race_r{round_index}.sqlite3"
        counter_db_path = (
            work_root / f"cold_start_race_r{round_index}_side_effects.sqlite3"
        )
        CrossProcessSideEffectCounter.initialize(counter_db_path)
        processes: list[Any] = []
        try:
            for process_index in range(PROCESS_COUNT):
                spec = {
                    "phase_prefix": phase_prefix,
                    "process_index": process_index,
                    "db_path": str(db_path),
                    "counter_db_path": str(counter_db_path),
                    "work_root": str(work_root),
                    "per_process": 1,
                    "seed": seed,
                    "payload": payload,
                    "delay_seconds": FAKE_AGENT_DELAY_SECONDS,
                }
                process = ctx.Process(
                    target=_cold_start_worker_main,
                    args=(spec,),
                    name=f"exp73-{phase_prefix}-p{process_index}",
                )
                process.start()
                processes.append(process)

            # Release both processes only after both are ready to construct,
            # so the brand-new DB sees truly simultaneous cold starts.
            _collect_worker_files(
                work_root,
                phase_prefix,
                "preready",
                processes,
                START_BARRIER_TIMEOUT_SECONDS,
                f"{phase_prefix} preready",
            )
            _atomic_write_json(
                work_root / f"{phase_prefix}_go.json",
                {"phase_prefix": phase_prefix, "released_ns": time.time_ns()},
            )
            worker_results = _collect_worker_files(
                work_root,
                phase_prefix,
                "result",
                processes,
                PHASE_TIMEOUT_SECONDS,
                f"{phase_prefix} result",
            )
            for process in processes:
                process.join(timeout=JOIN_TIMEOUT_SECONDS)
                if process.is_alive():
                    raise TimeoutError(
                        f"{phase_prefix} worker {process.name} "
                        "did not exit after output"
                    )
        except Exception:
            _terminate_processes(processes)
            raise

        failed_processes = [
            result
            for result in worker_results
            if result.get("failure_stage") is not None
        ]
        failure_stages = sorted(
            {
                result["failure_stage"]
                for result in failed_processes
                if result.get("failure_stage") is not None
            }
        )
        locked_stages = sorted(
            {
                result["failure_stage"]
                for result in failed_processes
                if result.get("failure_stage") is not None
                and _is_database_locked(result.get("error"))
            }
        )
        round_details.append(
            {
                "round": round_index + 1,
                "status": "failure" if failed_processes else "success",
                "failure_stages": failure_stages,
                "database_locked": bool(locked_stages),
                "database_locked_stages": locked_stages,
                "errors": [
                    result.get("error")
                    for result in worker_results
                    if result.get("error")
                ],
                "processes": worker_results,
            }
        )

    success_rounds = sum(
        1 for detail in round_details if detail["status"] == "success"
    )
    failure_rounds = rounds - success_rounds
    database_locked_failure_rounds = sum(
        1 for detail in round_details if detail["database_locked"]
    )
    failure_stage_round_counts: Counter[str] = Counter()
    failure_stage_process_counts: Counter[str] = Counter()
    database_locked_failure_stage_process_counts: Counter[str] = Counter()
    error_samples: list[dict[str, Any]] = []
    for detail in round_details:
        for stage in detail["failure_stages"]:
            failure_stage_round_counts[stage] += 1
        for process_result in detail["processes"]:
            stage = process_result.get("failure_stage")
            if stage is not None:
                failure_stage_process_counts[stage] += 1
                error = process_result.get("error")
                if _is_database_locked(error):
                    database_locked_failure_stage_process_counts[stage] += 1
                if error:
                    error_samples.append(
                        {
                            "round": detail["round"],
                            "process_index": process_result.get(
                                "process_index"
                            ),
                            "failure_stage": stage,
                            "error": error,
                        }
                    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "scenario": "cold_start_race",
        "description": (
            "Two processes race constructing their services against a "
            "brand-new SQLite database (no pre-initialisation, no construct "
            "retry), then each submits one submission with the same "
            "idempotency_key; repeated for the configured rounds."
        ),
        "rounds": rounds,
        "processes_per_round": PROCESS_COUNT,
        "submissions_per_process_per_round": 1,
        "db_preinitialized": False,
        "construct_retry_enabled": False,
        "success_rounds": success_rounds,
        "failure_rounds": failure_rounds,
        "success_plus_failure_equals_rounds": (
            success_rounds + failure_rounds == rounds
        ),
        "database_locked_failure_rounds": database_locked_failure_rounds,
        "failure_stage_round_counts": {
            "construct": int(failure_stage_round_counts.get("construct", 0)),
            "submit": int(failure_stage_round_counts.get("submit", 0)),
        },
        "failure_stage_process_counts": {
            "construct": int(failure_stage_process_counts.get("construct", 0)),
            "submit": int(failure_stage_process_counts.get("submit", 0)),
        },
        "database_locked_failure_stage_process_counts": {
            "construct": int(
                database_locked_failure_stage_process_counts.get(
                    "construct", 0
                )
            ),
            "submit": int(
                database_locked_failure_stage_process_counts.get("submit", 0)
            ),
        },
        "errors_count": sum(failure_stage_process_counts.values()),
        "error_samples": error_samples,
        "elapsed_ms": round(elapsed_ms, 3),
        "rounds_detail": round_details,
    }


def run_experiment(
        per_process: int = DEFAULT_PER_PROCESS,
        seed: int = DEFAULT_SEED,
        cold_start_rounds: int = COLD_START_ROUNDS,
) -> dict[str, Any]:
    """Run the three main scenarios, cold-start race, and return data."""

    if isinstance(per_process, bool) or not isinstance(per_process, int) or per_process < 1:
        raise ValueError("per_process must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(cold_start_rounds, bool)
        or not isinstance(cold_start_rounds, int)
        or cold_start_rounds < 1
    ):
        raise ValueError("cold_start_rounds must be a positive integer")

    payload_digest = _payload_digest(PAYLOAD, seed)
    # Use default-mode makedirs (not TemporaryDirectory 0o700) to avoid Windows
    # ACL issues creating SQLite files, matching concurrent_duplicate.py.
    work_root = (
        Path(tempfile.gettempdir())
        / f"exp73-multi-instance-{uuid.uuid4().hex}"
    )
    os.makedirs(work_root, exist_ok=True)
    try:
        same_key, state_consistency = _run_scenario(
            scenario="same_key",
            description=(
                "Two processes each concurrently submit per_process requests "
                "with one shared idempotency_key and identical payload."
            ),
            expected_unique_runs=1,
            per_process=per_process,
            seed=seed,
            payload=PAYLOAD,
            work_root=work_root,
        )
        different_keys, _ = _run_scenario(
            scenario="different_keys",
            description=(
                "Two processes each concurrently submit per_process requests, "
                "every submission with a unique idempotency_key."
            ),
            expected_unique_runs=PROCESS_COUNT * per_process,
            per_process=per_process,
            seed=seed,
            payload=PAYLOAD,
            work_root=work_root,
        )
        mixed, _ = _run_scenario(
            scenario="mixed",
            description=(
                "Two processes split per_process shared-key submissions "
                "(half each) plus per_process unique-key submissions."
            ),
            expected_unique_runs=1 + per_process,
            per_process=per_process,
            seed=seed,
            payload=PAYLOAD,
            work_root=work_root,
        )
        cold_start_race = _run_cold_start_race(
            rounds=cold_start_rounds,
            seed=seed,
            payload=PAYLOAD,
            work_root=work_root,
        )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    return {
        "experiment": "exp73-multi-instance-idempotency-state-consistency",
        "environment": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "sqlite_version": sqlite3.sqlite_version,
        },
        "parameters": {
            "per_process": per_process,
            "seed": seed,
            "processes": PROCESS_COUNT,
            "start_method": "spawn",
            "payload": PAYLOAD,
            "payload_digest": payload_digest,
            "fake_agent_delay_ms": FAKE_AGENT_DELAY_SECONDS * 1000.0,
            "terminal_wait_timeout_seconds": TERMINAL_WAIT_TIMEOUT_SECONDS,
            "terminal_poll_interval_seconds": TERMINAL_POLL_INTERVAL_SECONDS,
            "fresh_sqlite_per_scenario": True,
            "main_scenarios_db_preinitialized": True,
            "construct_max_retries": CONSTRUCT_MAX_RETRIES,
            "construct_retry_backoff_seconds": (
                CONSTRUCT_RETRY_BACKOFF_SECONDS
            ),
            "construct_retry_backoff_max_seconds": (
                CONSTRUCT_RETRY_BACKOFF_MAX_SECONDS
            ),
            "cold_start_race_rounds": cold_start_rounds,
            "side_effect_counting": (
                "实验侧跨进程计数手段：每场景独立共享 SQLite 计数表 "
                "execution_events，每次 FakeAgent 实际执行原子 INSERT 一行（+1）；"
                "非生产代码。"
            ),
        },
        "scenarios": {
            "same_key": same_key,
            "different_keys": different_keys,
            "mixed": mixed,
            "state_consistency": state_consistency,
            "cold_start_race": cold_start_race,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #73 D2: multi-instance idempotency and state "
            "consistency (two spawned processes sharing one temporary SQLite "
            "database per scenario, fake agent, no network)."
        )
    )
    parser.add_argument(
        "--per-process", type=int, default=DEFAULT_PER_PROCESS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--cold-start-rounds", type=int, default=COLD_START_ROUNDS
    )
    parser.add_argument("--out", default=None, help="Write JSON result to path")
    args = parser.parse_args(argv)

    result = run_experiment(
        per_process=args.per_process,
        seed=args.seed,
        cold_start_rounds=args.cold_start_rounds,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())