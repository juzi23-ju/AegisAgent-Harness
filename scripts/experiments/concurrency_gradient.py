"""Experiment #73: concurrency gradient + same-key/different-key control.

Service-layer experiment against the real ``ExecutionService`` with a fake
runner, an independent temporary SQLite database per concurrency level (and
per control group), no real model or network calls:

* Concurrency gradient: levels ``20, 50, 100, 200, 500``; each level submits
  ``concurrency`` jobs with unique idempotency keys; a ``threading.Barrier``
  synchronises the start of all workers.  Measures wall time, submit-return
  QPS, terminal QPS, submit-call and to-terminal latency percentiles, errors,
  unique runs, side-effect executions, and process resource peaks/means
  sampled by a background thread every 50 ms.
* Same-key vs different-key control at concurrency 100: one group shares one
  idempotency key, the other uses one unique key per submission.

Importable API: ``run_experiment(levels=None, seed=20261223)`` returns the
result dict; CLI prints JSON and optionally writes ``--out``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegis_agent.service import ExecutionService  # noqa: E402

DEFAULT_LEVELS = (20, 50, 100, 200, 500)
DEFAULT_SEED = 20261223
FAKE_AGENT_DELAY_SECONDS = 0.005
SAME_KEY_CONCURRENCY = 100
SAMPLING_INTERVAL_SECONDS = 0.05
TERMINAL_WAIT_TIMEOUT_SECONDS = 30.0
TERMINAL_POLL_INTERVAL_SECONDS = 0.001
BARRIER_TIMEOUT_SECONDS = 120.0
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
PAYLOAD: dict[str, Any] = {
    "experiment": "exp73-concurrency-gradient",
    "payload": "same-payload",
}


def _canonical_payload(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _payload_digest(payload: Any, seed: int) -> str:
    raw = f"{seed}:{_canonical_payload(payload)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class FakeAgent:
    """Deterministic fake runner with thread-safe side-effect counting."""

    def __init__(
            self,
            seed: int,
            delay_seconds: float = FAKE_AGENT_DELAY_SECONDS,
    ) -> None:
        self.seed = int(seed)
        self.delay_seconds = float(delay_seconds)
        self._lock = threading.Lock()
        self._executions = 0

    @property
    def side_effects(self) -> int:
        with self._lock:
            return self._executions

    def __call__(self, input_value: Any, cancellation_token: Any) -> dict[str, Any]:
        with self._lock:
            self._executions += 1
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        digest = _payload_digest(input_value, self.seed)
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


def _percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile: rank = ceil(p/100 * n), 1-based."""

    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    index = min(len(ordered) - 1, rank - 1)
    return ordered[index]


def _fmt_exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def _windows_rss_mb() -> float | None:
    """RSS (WorkingSetSize) in MB on Windows via psapi; None otherwise."""

    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return None
        return counters.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        return None


def _resource_stats(values: list[float | int | None]) -> dict[str, float | None]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"peak": None, "mean": None}
    return {
        "peak": round(max(clean), 3),
        "mean": round(sum(clean) / len(clean), 3),
    }


class ResourceSampler:
    """Background process-resource sampler (CPU%, RSS MB, active threads).

    Samples every ``interval_seconds`` plus one final sample when stopped.
    CPU% uses ``psutil.Process.cpu_percent(interval=None)`` when psutil is
    available, otherwise ``time.process_time()`` delta divided by
    ``time.perf_counter()`` wall delta times 100.  RSS uses psutil when
    available, otherwise Windows ``GetProcessMemoryInfo`` (WorkingSetSize).
    Active thread count is ``threading.active_count()`` as a proxy for
    concurrent connections/worker threads; the service layer has no real
    network connections.
    """

    def __init__(self, interval_seconds: float = SAMPLING_INTERVAL_SECONDS) -> None:
        self.interval_seconds = float(interval_seconds)
        self._stop_event = threading.Event()
        self._samples: list[dict[str, Any]] = []
        self._thread: threading.Thread | None = None
        self._prev_proc_time: float | None = None
        self._prev_wall_time: float | None = None
        self._psutil_process: Any = None
        self._psutil_version: str | None = None
        try:
            import psutil  # type: ignore

            self._psutil_process = psutil.Process(os.getpid())
            self._psutil_version = getattr(psutil, "__version__", None)
            self._psutil_process.cpu_percent(interval=None)
        except Exception:
            self._psutil_process = None
            self._psutil_version = None

    def start(self) -> None:
        self._prev_proc_time = time.process_time()
        self._prev_wall_time = time.perf_counter()
        if self._psutil_process is not None:
            try:
                self._psutil_process.cpu_percent(interval=None)
            except Exception:
                pass
        self._thread = threading.Thread(
            target=self._loop,
            name="exp73-resource-sampler",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self._take_sample()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        self._take_sample()
        return self._summary()

    def _take_sample(self) -> None:
        now = time.perf_counter()
        proc_time = time.process_time()
        cpu: float | None = None
        if self._psutil_process is not None:
            try:
                cpu = float(self._psutil_process.cpu_percent(interval=None))
            except Exception:
                cpu = None
        elif self._prev_proc_time is not None and self._prev_wall_time is not None:
            wall_delta = now - self._prev_wall_time
            if wall_delta > 0:
                cpu = (proc_time - self._prev_proc_time) / wall_delta * 100.0
        self._prev_proc_time = proc_time
        self._prev_wall_time = now

        rss_mb: float | None
        if self._psutil_process is not None:
            try:
                rss_mb = self._psutil_process.memory_info().rss / (1024.0 * 1024.0)
            except Exception:
                rss_mb = None
        else:
            rss_mb = _windows_rss_mb()
        self._samples.append(
            {
                "wall_time": now,
                "cpu_percent": cpu,
                "rss_mb": rss_mb,
                "threads": threading.active_count(),
            }
        )

    def _summary(self) -> dict[str, Any]:
        psutil_available = self._psutil_process is not None
        if psutil_available:
            cpu_method = "psutil.Process.cpu_percent(interval=None)"
            cpu_note = (
                "Process CPU percent from psutil; 100 = one fully used logical "
                "core, values may exceed 100 on multi-core hosts."
            )
            rss_method = "psutil.Process.memory_info().rss"
            rss_note = "RSS in MB from psutil."
        else:
            cpu_method = "time.process_time_delta"
            cpu_note = (
                "psutil unavailable: CPU percent estimated as "
                "(process_time delta / perf_counter wall delta) * 100 for each "
                "sampling interval; 100 = one fully used logical core and "
                "values may exceed 100 with multiple busy threads on multi-core."
            )
            rss_method = (
                "windows_GetProcessMemoryInfo_WorkingSetSize"
                if os.name == "nt"
                else "unavailable"
            )
            rss_note = (
                "psutil unavailable: RSS in MB from Windows "
                "GetProcessMemoryInfo WorkingSetSize via ctypes."
                if os.name == "nt"
                else "psutil unavailable and no stdlib RSS fallback on this platform."
            )
        return {
            "sampling_interval_ms": round(self.interval_seconds * 1000.0, 3),
            "sampling_note": (
                "Background thread samples every interval, plus one final sample "
                "after the batch finishes and before worker-pool shutdown; window "
                "starts just before worker-pool creation."
            ),
            "sample_count": len(self._samples),
            "cpu_method": cpu_method,
            "cpu_note": cpu_note,
            "rss_method": rss_method,
            "rss_note": rss_note,
            "thread_note": (
                "threading.active_count() samples; proxy for concurrent "
                "connections/worker threads. The service layer has no real "
                "network connections."
            ),
            "cpu_percent": _resource_stats(
                [sample["cpu_percent"] for sample in self._samples]
            ),
            "rss_mb": _resource_stats(
                [sample["rss_mb"] for sample in self._samples]
            ),
            "threads": _resource_stats(
                [sample["threads"] for sample in self._samples]
            ),
        }


def _temp_service(concurrency: int, agent: FakeAgent) -> "_TempService":
    return _TempService(concurrency, agent)


class _TempService:
    """Context manager: fresh temporary SQLite DB + ExecutionService."""

    def __init__(self, concurrency: int, agent: FakeAgent) -> None:
        self.concurrency = concurrency
        self.agent = agent
        self.tmp_dir: Path | None = None
        self.service: ExecutionService | None = None

    def __enter__(self) -> ExecutionService:
        # tempfile.TemporaryDirectory uses mode 0o700 which can block SQLite
        # file creation on some Windows builds; use default-mode makedirs
        # (same approach as concurrent_duplicate.py / tests/test_service_runs.py).
        self.tmp_dir = (
            Path(tempfile.gettempdir())
            / f"exp73-concurrency-gradient-{uuid.uuid4().hex}"
        )
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.service = ExecutionService(
            self.tmp_dir / "runs.db",
            runner=self.agent,
            max_workers=self.concurrency,
            max_active_runs=self.concurrency,
            max_queued_runs=max(64, self.concurrency * 4),
        )
        return self.service

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.service is not None:
            self.service.close()
        if self.tmp_dir is not None:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


def _placeholder_result(
        index: int,
        key: str,
        error_type: str,
        error: str,
) -> dict[str, Any]:
    return {
        "index": index,
        "key": key,
        "run_id": None,
        "status": "error",
        "submit_ms": None,
        "terminal_ms": None,
        "error_type": error_type,
        "error": error[:300],
        "_started": None,
        "_submit_ended": None,
        "_done": None,
        "_submit_ok": False,
    }


def _submit_once(
        service: ExecutionService,
        barrier: threading.Barrier,
        payload: Any,
        key: str,
        index: int,
) -> dict[str, Any]:
    try:
        barrier.wait(timeout=BARRIER_TIMEOUT_SECONDS)
    except threading.BrokenBarrierError:
        return _placeholder_result(
            index, key, "broken_barrier", "BrokenBarrierError: barrier broken"
        )
    started = time.perf_counter()
    try:
        record = service.submit(payload, idempotency_key=key)
    except Exception as exc:  # noqa: BLE001 - recorded as raw experiment data
        submit_ended = time.perf_counter()
        return {
            "index": index,
            "key": key,
            "run_id": None,
            "status": "error",
            "submit_ms": None,
            "terminal_ms": (submit_ended - started) * 1000.0,
            "error_type": type(exc).__name__,
            "error": _fmt_exc(exc),
            "_started": started,
            "_submit_ended": submit_ended,
            "_done": submit_ended,
            "_submit_ok": False,
        }
    submit_ended = time.perf_counter()
    submit_ms = (submit_ended - started) * 1000.0
    run_id = getattr(record, "id", None)
    try:
        final = service.wait_for_terminal(
            run_id,
            timeout=TERMINAL_WAIT_TIMEOUT_SECONDS,
            poll_interval=TERMINAL_POLL_INTERVAL_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as raw experiment data
        done = time.perf_counter()
        return {
            "index": index,
            "key": key,
            "run_id": run_id,
            "status": "error",
            "submit_ms": submit_ms,
            "terminal_ms": (done - started) * 1000.0,
            "error_type": type(exc).__name__,
            "error": _fmt_exc(exc),
            "_started": started,
            "_submit_ended": submit_ended,
            "_done": done,
            "_submit_ok": True,
        }
    done = time.perf_counter()
    if final is None:
        status = "missing"
        error_type = "missing_terminal_record"
        error = "missing_terminal_record"
    else:
        status = _status_value(final.status)
        if status not in TERMINAL_STATUSES:
            error_type = "timeout_non_terminal"
            error = f"timeout_non_terminal: {status}"
        elif status != "succeeded":
            error_type = f"terminal_status_{status}"
            error = f"terminal_status_{status}"
        else:
            error_type = None
            error = None
    return {
        "index": index,
        "key": key,
        "run_id": run_id,
        "status": status,
        "submit_ms": submit_ms,
        "terminal_ms": (done - started) * 1000.0,
        "error_type": error_type,
        "error": error,
        "_started": started,
        "_submit_ended": submit_ended,
        "_done": done,
        "_submit_ok": True,
    }


def _run_batch(
        service: ExecutionService,
        *,
        concurrency: int,
        key_fn: Callable[[int], str],
        payload: Any,
        sampling_interval_seconds: float,
) -> dict[str, Any]:
    sampler = ResourceSampler(sampling_interval_seconds)
    barrier = threading.Barrier(concurrency + 1)
    raw: list[dict[str, Any]] = []
    pool: ThreadPoolExecutor | None = None
    pool_error: str | None = None
    submit_failures: list[tuple[int, str]] = []
    futures: dict[int, Future[dict[str, Any]]] = {}
    total_end: float | None = None

    sampler.start()
    try:
        try:
            pool = ThreadPoolExecutor(
                max_workers=concurrency,
                thread_name_prefix="exp73",
            )
        except Exception as exc:  # noqa: BLE001
            pool_error = _fmt_exc(exc)
            barrier.abort()
        if pool is not None:
            for index in range(concurrency):
                try:
                    futures[index] = pool.submit(
                        _submit_once,
                        service,
                        barrier,
                        payload,
                        key_fn(index),
                        index,
                    )
                except Exception as exc:  # noqa: BLE001
                    submit_failures.append((index, _fmt_exc(exc)))
                    barrier.abort()
                    break
            if not barrier.broken:
                try:
                    barrier.wait(timeout=BARRIER_TIMEOUT_SECONDS)
                except threading.BrokenBarrierError:
                    barrier.abort()
            for index in sorted(futures):
                try:
                    raw.append(futures[index].result())
                except Exception as exc:  # noqa: BLE001
                    raw.append(
                        _placeholder_result(
                            index,
                            key_fn(index),
                            "future_error",
                            _fmt_exc(exc),
                        )
                    )
        last_attempted = max(futures) if futures else -1
        reason = pool_error or (
            submit_failures[0][1]
            if submit_failures
            else "thread pool unavailable"
        )
        for index in range(last_attempted + 1, concurrency):
            raw.append(
                _placeholder_result(
                    index, key_fn(index), "not_submitted", reason
                )
            )
        total_end = time.perf_counter()
    finally:
        resources = sampler.stop()
        if pool is not None:
            pool.shutdown(wait=True)
    raw.sort(key=lambda item: item["index"])
    return {"raw": raw, "total_end": total_end, "resources": resources}


def _latency_summary(values: list[float]) -> dict[str, float | int | None]:
    p50 = _percentile(values, 50.0)
    p95 = _percentile(values, 95.0)
    p99 = _percentile(values, 99.0)
    return {
        "p50": round(p50, 3) if p50 is not None else None,
        "p95": round(p95, 3) if p95 is not None else None,
        "p99": round(p99, 3) if p99 is not None else None,
        "sample_count": len(values),
    }


def _summarize_batch(
        raw: list[dict[str, Any]],
        *,
        expected_submissions: int,
        side_effects: int,
        total_end: float | None,
        resources: dict[str, Any],
        service: ExecutionService,
) -> dict[str, Any]:
    submissions = len(raw)
    submit_latencies = [
        item["submit_ms"]
        for item in raw
        if item["submit_ms"] is not None
    ]
    terminal_latencies = [
        item["terminal_ms"]
        for item in raw
        if item["terminal_ms"] is not None
    ]
    error_items = [item for item in raw if item["error"] is not None]
    error_types = Counter(
        item["error_type"] or "unknown" for item in error_items
    )
    error_samples: list[str] = []
    for item in error_items:
        text = str(item["error"])
        if text not in error_samples:
            error_samples.append(text)
        if len(error_samples) >= 3:
            break
    statuses = Counter(item["status"] for item in raw)
    returned_ids = [
        item["run_id"] for item in raw if item["run_id"] is not None
    ]
    unique_ids = sorted(set(returned_ids))

    run_statuses: Counter[str] = Counter()
    for run_id in unique_ids:
        persisted = service.get(run_id)
        status = (
            _status_value(persisted.status)
            if persisted is not None
            else "missing"
        )
        run_statuses[status] += 1

    started_times = [
        item["_started"] for item in raw if item["_started"] is not None
    ]
    submit_ends = [
        item["_submit_ended"]
        for item in raw
        if item["_submit_ended"] is not None
    ]
    done_times = [
        item["_done"] for item in raw if item["_done"] is not None
    ]
    phase_start = min(started_times) if started_times else None
    submit_phase_ms: float | None = None
    if phase_start is not None and submit_ends:
        submit_phase_ms = (max(submit_ends) - phase_start) * 1000.0
    total_elapsed_ms: float | None = None
    if phase_start is not None and total_end is not None:
        total_elapsed_ms = (total_end - phase_start) * 1000.0
    elif phase_start is not None and done_times:
        total_elapsed_ms = (max(done_times) - phase_start) * 1000.0

    submit_returned = sum(1 for item in raw if item["_submit_ok"])
    terminal_reached = sum(
        1 for item in raw if item["status"] in TERMINAL_STATUSES
    )
    submit_qps: float | None = None
    if submit_phase_ms is not None and submit_phase_ms > 0:
        submit_qps = submit_returned / (submit_phase_ms / 1000.0)
    terminal_qps: float | None = None
    if total_elapsed_ms is not None and total_elapsed_ms > 0:
        terminal_qps = terminal_reached / (total_elapsed_ms / 1000.0)

    errors = len(error_items)
    return {
        "submissions": submissions,
        "expected_submissions": expected_submissions,
        "unique_idempotency_keys": len({item["key"] for item in raw}),
        "errors": errors,
        "error_rate": (
            round(errors / submissions, 6) if submissions else None
        ),
        "error_types": dict(sorted(error_types.items())),
        "error_samples": error_samples,
        "statuses": dict(sorted(statuses.items())),
        "succeeded": statuses.get("succeeded", 0),
        "failed": statuses.get("failed", 0),
        "unique_runs": len(unique_ids),
        "unique_run_statuses": dict(sorted(run_statuses.items())),
        "returned_run_id_count": len(returned_ids),
        "unique_returned_run_ids": len(unique_ids),
        "side_effects": side_effects,
        "total_elapsed_ms": (
            round(total_elapsed_ms, 3)
            if total_elapsed_ms is not None
            else None
        ),
        "submit_phase_ms": (
            round(submit_phase_ms, 3)
            if submit_phase_ms is not None
            else None
        ),
        "submit_returned_count": submit_returned,
        "submit_qps": round(submit_qps, 3) if submit_qps is not None else None,
        "terminal_reached_count": terminal_reached,
        "terminal_qps": (
            round(terminal_qps, 3) if terminal_qps is not None else None
        ),
        "submit_latency_ms": _latency_summary(submit_latencies),
        "terminal_latency_ms": _latency_summary(terminal_latencies),
        "resources": resources,
    }


def _run_level(
        concurrency: int,
        *,
        seed: int,
        payload: Any,
        sampling_interval_seconds: float,
) -> dict[str, Any]:
    agent = FakeAgent(seed=seed)

    def key_fn(index: int) -> str:
        return (
            f"exp73-gradient-c{concurrency}-i{index}-seed{seed}"
        )

    with _temp_service(concurrency, agent) as service:
        side_effects_before = agent.side_effects
        batch = _run_batch(
            service,
            concurrency=concurrency,
            key_fn=key_fn,
            payload=payload,
            sampling_interval_seconds=sampling_interval_seconds,
        )
        side_effects = agent.side_effects - side_effects_before
        summary = _summarize_batch(
            batch["raw"],
            expected_submissions=concurrency,
            side_effects=side_effects,
            total_end=batch["total_end"],
            resources=batch["resources"],
            service=service,
        )
    return {"concurrency": concurrency, **summary}


def _run_control_group(
        group: str,
        *,
        concurrency: int,
        seed: int,
        payload: Any,
        sampling_interval_seconds: float,
) -> dict[str, Any]:
    agent = FakeAgent(seed=seed)

    def key_fn(index: int) -> str:
        if group == "same_key":
            return f"exp73-samekey-c{concurrency}-seed{seed}"
        return f"exp73-diffkey-c{concurrency}-i{index}-seed{seed}"

    with _temp_service(concurrency, agent) as service:
        side_effects_before = agent.side_effects
        batch = _run_batch(
            service,
            concurrency=concurrency,
            key_fn=key_fn,
            payload=payload,
            sampling_interval_seconds=sampling_interval_seconds,
        )
        side_effects = agent.side_effects - side_effects_before
        summary = _summarize_batch(
            batch["raw"],
            expected_submissions=concurrency,
            side_effects=side_effects,
            total_end=batch["total_end"],
            resources=batch["resources"],
            service=service,
        )
    if group == "same_key":
        duplicate_side_effects = side_effects - 1
        duplicate_definition = "side_effects - 1"
        expected_unique_run_ids = 1
    else:
        duplicate_side_effects = side_effects - summary["submissions"]
        duplicate_definition = "side_effects - submissions"
        expected_unique_run_ids = summary["submissions"]
    returned_run_ids_consistent = (
        summary["returned_run_id_count"] == summary["submissions"]
        and summary["unique_returned_run_ids"] == expected_unique_run_ids
    )
    return {
        "idempotency_key_mode": group,
        **summary,
        "duplicate_side_effects": duplicate_side_effects,
        "duplicate_side_effects_definition": duplicate_definition,
        "expected_unique_run_ids": expected_unique_run_ids,
        "returned_run_ids_consistent": returned_run_ids_consistent,
    }


def _environment(sampling_interval_seconds: float) -> dict[str, Any]:
    psutil_version: str | None = None
    psutil_available = False
    try:
        import psutil  # type: ignore

        psutil_available = True
        psutil_version = getattr(psutil, "__version__", None)
    except Exception:
        psutil_available = False
    if psutil_available:
        cpu_method = "psutil.Process.cpu_percent(interval=None)"
        rss_method = "psutil.Process.memory_info().rss"
    else:
        cpu_method = "time.process_time_delta"
        rss_method = (
            "windows_GetProcessMemoryInfo_WorkingSetSize"
            if os.name == "nt"
            else "unavailable"
        )
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "psutil_available": psutil_available,
        "psutil_version": psutil_version,
        "cpu_sampling_method": cpu_method,
        "rss_sampling_method": rss_method,
        "sampling_interval_ms": round(sampling_interval_seconds * 1000.0, 3),
    }


def run_experiment(
        levels: list[int] | tuple[int, ...] | None = None,
        seed: int = DEFAULT_SEED,
        *,
        sampling_interval_seconds: float = SAMPLING_INTERVAL_SECONDS,
        same_key_concurrency: int = SAME_KEY_CONCURRENCY,
) -> dict[str, Any]:
    """Run the concurrency gradient and same-key control; return JSON dict."""

    if levels is None:
        level_list = list(DEFAULT_LEVELS)
    elif isinstance(levels, (str, bytes)) or not isinstance(levels, (list, tuple)):
        raise ValueError("levels must be a non-empty sequence of positive integers")
    else:
        level_list = list(levels)
    if not level_list or any(
        isinstance(level, bool) or not isinstance(level, int) or level < 1
        for level in level_list
    ):
        raise ValueError("levels must be a non-empty sequence of positive integers")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(sampling_interval_seconds, bool)
        or not isinstance(sampling_interval_seconds, (int, float))
        or sampling_interval_seconds <= 0
    ):
        raise ValueError("sampling_interval_seconds must be positive")
    if (
        isinstance(same_key_concurrency, bool)
        or not isinstance(same_key_concurrency, int)
        or same_key_concurrency < 1
    ):
        raise ValueError("same_key_concurrency must be a positive integer")

    sampling_interval_seconds = float(sampling_interval_seconds)
    payload_digest = _payload_digest(PAYLOAD, seed)

    gradient = [
        _run_level(
            level,
            seed=seed,
            payload=PAYLOAD,
            sampling_interval_seconds=sampling_interval_seconds,
        )
        for level in level_list
    ]
    same_key = _run_control_group(
        "same_key",
        concurrency=same_key_concurrency,
        seed=seed,
        payload=PAYLOAD,
        sampling_interval_seconds=sampling_interval_seconds,
    )
    different_key = _run_control_group(
        "different_key",
        concurrency=same_key_concurrency,
        seed=seed,
        payload=PAYLOAD,
        sampling_interval_seconds=sampling_interval_seconds,
    )

    return {
        "experiment": "exp73-concurrency-gradient",
        "environment": _environment(sampling_interval_seconds),
        "parameters": {
            "levels": level_list,
            "seed": seed,
            "fake_agent": (
                "FakeAgent: deterministic digest, thread-safe side-effect "
                "counter, fixed 5ms sleep per execution"
            ),
            "fake_agent_delay_ms": FAKE_AGENT_DELAY_SECONDS * 1000.0,
            "service": (
                "aegis_agent.service.ExecutionService with a fresh temporary "
                "SQLite database per concurrency level and per control group"
            ),
            "payload": PAYLOAD,
            "payload_digest": payload_digest,
            "terminal_wait_timeout_seconds": TERMINAL_WAIT_TIMEOUT_SECONDS,
            "terminal_poll_interval_seconds": TERMINAL_POLL_INTERVAL_SECONDS,
            "barrier_timeout_seconds": BARRIER_TIMEOUT_SECONDS,
            "percentile_method": "nearest-rank (ceil(p/100*n))",
            "submit_qps_definition": (
                "count of submit() calls that returned without raising / "
                "seconds from barrier release to the last submit() return"
            ),
            "terminal_qps_definition": (
                "count of submissions whose wait_for_terminal() returned a "
                "terminal status / seconds from barrier release until all "
                "futures completed (before worker-pool shutdown)"
            ),
            "submit_latency_definition": (
                "wall time of service.submit() call per submission (ms)"
            ),
            "terminal_latency_definition": (
                "wall time from barrier release / submission start until "
                "wait_for_terminal() returned (ms)"
            ),
            "error_definition": (
                "submission with an exception, missing terminal record, "
                "non-terminal timeout, or terminal status other than succeeded"
            ),
            "same_key_comparison_concurrency": same_key_concurrency,
            "same_key_duplicate_side_effects_definition": "side_effects - 1",
            "different_key_duplicate_side_effects_definition": (
                "side_effects - submissions"
            ),
            "same_key_groups": {
                "same_key": "all submissions share one idempotency_key",
                "different_key": "every submission uses a unique idempotency_key",
            },
            "fresh_sqlite_per_level_and_group": True,
            "resource_sampling_interval_ms": round(
                sampling_interval_seconds * 1000.0, 3
            ),
        },
        "gradient": gradient,
        "same_key_comparison": {
            "concurrency": same_key_concurrency,
            "groups": {
                "same_key": same_key,
                "different_key": different_key,
            },
        },
    }


def _parse_levels(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("levels must not be empty")
    levels: list[int] = []
    for part in parts:
        try:
            level = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid concurrency level: {part!r}"
            ) from exc
        if level < 1:
            raise argparse.ArgumentTypeError(
                f"concurrency level must be positive: {level}"
            )
        levels.append(level)
    return levels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #73: concurrency gradient + same-key/different-key "
            "control (service layer, fake agent, temporary SQLite)."
        )
    )
    parser.add_argument(
        "--levels",
        type=_parse_levels,
        default=list(DEFAULT_LEVELS),
        help="Comma-separated concurrency levels (default: 20,50,100,200,500)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=None, help="Write JSON result to path")
    args = parser.parse_args(argv)

    result = run_experiment(levels=args.levels, seed=args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())