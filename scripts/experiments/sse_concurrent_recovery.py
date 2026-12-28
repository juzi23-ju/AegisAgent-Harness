"""#73 D3 concurrent SSE multi-subscriber disconnect/recovery experiment.

Runs real FastAPI app instances backed by temporary SQLite event stores through
Starlette's TestClient (ASGI layer, not a real TCP socket) with a gated fake
runner.  For each subscriber-count tier, N subscribers subscribe concurrently,
all disconnect together after receiving a fixed number of tick events, a fixed
number of events are produced while everyone is disconnected, and then all
subscribers reconnect together.

Two reconnect semantics are exercised per tier:
- ``cursor``: reconnect with ``Last-Event-ID`` equal to the last seq received
  before disconnect (the recovery mechanism).
- ``control``: reconnect without any cursor (no ``Last-Event-ID`` and no
  ``after``); the server replays from the start of the retention window, so
  already-received events are duplicated (ablation control, same convention as
  exp66/sse_recovery.py).

Default tiers are [10, 25]: a 50-subscriber tier was attempted and found
infeasible under the unmodified production app because concurrent subscribe
requests beyond roughly 32 receive HTTP 429 (rate/concurrency limiting).  The
50 tier is therefore dropped from the default gradient and recorded as
evidence for a follow-up decision; ``--subscribers 50`` remains accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aegis_agent.service import create_app  # noqa: E402
from tests._streaming_testclient import StreamingTestClient  # noqa: E402

# Report parameters (overridable via CLI / run_experiment for ad-hoc runs).
DEFAULT_SUBSCRIBERS = (10, 25)
DEFAULT_SEED = 20261223
DEFAULT_TICK_TOTAL = 60
DEFAULT_BREAKPOINT = 25  # ticks received by every subscriber before disconnect
DEFAULT_DISCONNECT_TICKS = 10
DEFAULT_EVENT_BUFFER_SIZE = 1000
DEFAULT_POLL_INTERVAL = 0.01
DEFAULT_HEARTBEAT_INTERVAL = 30.0
DEFAULT_BARRIER_TIMEOUT = 120.0
DEFAULT_JOIN_TIMEOUT = 180.0
DEFAULT_OUTPUT = Path("docs/experiments/sse-concurrent-recovery.json")
TICK_EVENT_TYPE = "custom.tick"
GROUPS = ("cursor", "control")


class GatedRunner:
    """Fake runner that blocks until released, so events can be injected."""

    def __init__(self, release_timeout: float = 60.0) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self._lock = threading.Lock()
        self._release_timeout = release_timeout

    def __call__(self, input_value: Any, cancellation_token: Any) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
        self.started.set()
        self.release.wait(timeout=self._release_timeout)
        return {"echo": input_value}


def _iter_sse(response: Any) -> Iterable[dict[str, Any]]:
    """Parse an SSE response body into frame dictionaries (comments included)."""

    frame: dict[str, Any] = {}
    data_lines: list[str] = []
    for raw_line in response.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if line == "":
            if frame or data_lines:
                if data_lines:
                    frame["data"] = json.loads("\n".join(data_lines))
                yield frame
            frame = {}
            data_lines = []
            continue
        if line.startswith(":"):
            frame["comment"] = line[1:].strip()
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data_lines.append(value)
            else:
                frame[field] = value


@contextmanager
def _temp_dir(prefix: str) -> Iterator[Path]:
    """Temporary directory with default permissions (Windows sandbox friendly)."""

    path = Path(tempfile.gettempdir()) / f"{prefix}{uuid.uuid4().hex}"
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _append_tick(service: Any, run_id: str, tick_index: int, phase: str) -> int:
    event = service.append_event(
        run_id,
        TICK_EVENT_TYPE,
        {"experiment": "exp73", "tick": tick_index, "phase": phase},
    )
    if event is None:
        raise RuntimeError(f"append_event returned None for tick {tick_index}")
    return int(event.seq)


def _status_detail(response: Any) -> str:
    """Return HTTP status plus a short body snippet for error evidence."""

    body = ""
    try:
        response.read()
        body = " ".join(response.text.split())[:200]
    except Exception:  # pragma: no cover - defensive
        pass
    detail = f"status {response.status_code}"
    if body:
        detail += f" body={body}"
    return detail


def _percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100)."""

    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    index = min(rank, len(ordered)) - 1
    return round(float(ordered[index]), 3)


def _time_stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "min": round(min(values), 3) if values else None,
        "max": round(max(values), 3) if values else None,
    }


def _run_tier(
        *,
        subscribers: int,
        group: str,
        seed: int,
        tick_total: int,
        breakpoint: int,
        disconnect_ticks: int,
        event_buffer_size: int = DEFAULT_EVENT_BUFFER_SIZE,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        barrier_timeout: float = DEFAULT_BARRIER_TIMEOUT,
        join_timeout: float = DEFAULT_JOIN_TIMEOUT,
) -> dict[str, Any]:
    """Run one subscriber-count tier for one reconnect semantic."""

    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}")
    if subscribers < 1:
        raise ValueError("subscribers must be at least 1")
    if not (0 < breakpoint <= tick_total - disconnect_ticks):
        raise ValueError(
            "breakpoint must satisfy 0 < breakpoint <= tick_total - disconnect_ticks"
        )

    runner = GatedRunner()
    producer: threading.Thread | None = None
    tier_start = time.perf_counter()
    with _temp_dir("aegis-agent-exp73-") as tmp_path:
        db_path = tmp_path / "runs.db"
        app = create_app(
            db_path,
            runner=runner,
            heartbeat_interval=heartbeat_interval,
            poll_interval=poll_interval,
            event_buffer_size=event_buffer_size,
        )
        subscriber_records: list[dict[str, Any]] = [
            {
                "subscriber": idx,
                "errors": [],
                "before_seqs": [],
                "reconnect_seqs": [],
                "last_seq_before_disconnect": None,
                "first_replay_ms": None,
                "stream_end_ms": None,
            }
            for idx in range(subscribers)
        ]
        producer_errors: list[str] = []
        try:
            with StreamingTestClient(app) as client:
                created = client.post(
                    "/runs",
                    json={"input": f"exp73-{group}-n{subscribers}-seed{seed}"},
                )
                if created.status_code != 202:
                    raise RuntimeError(
                        f"POST /runs failed: {created.status_code} {created.text}"
                    )
                run_id = created.json()["id"]
                if not runner.started.wait(timeout=30.0):
                    raise RuntimeError("gated runner did not start")

                service = app.state.service

                # Produce only the breakpoint's worth of ticks before subscribing.
                for tick_index in range(breakpoint):
                    _append_tick(service, run_id, tick_index, "before_disconnect")

                # Phase 1: all subscribers subscribe together, receive the same
                # breakpoint ticks, then close their streams together.
                subscribe_barrier = threading.Barrier(subscribers)
                disconnect_barrier = threading.Barrier(subscribers)

                def initial_subscriber(idx: int) -> None:
                    record = subscriber_records[idx]
                    try:
                        subscribe_barrier.wait(timeout=barrier_timeout)
                        ticks_seen = 0
                        with client.stream(
                                "GET", f"/runs/{run_id}/events"
                        ) as response:
                            if response.status_code != 200:
                                raise RuntimeError(
                                    "initial stream "
                                    f"{_status_detail(response)}"
                                )
                            for frame in _iter_sse(response):
                                if "comment" in frame:
                                    continue
                                seq = int(frame["id"])
                                record["before_seqs"].append(seq)
                                if frame.get("event") == TICK_EVENT_TYPE:
                                    ticks_seen += 1
                                    if ticks_seen >= breakpoint:
                                        # Hold the connection open until every
                                        # subscriber has reached the breakpoint,
                                        # then all close at the same time.
                                        disconnect_barrier.wait(
                                            timeout=barrier_timeout
                                        )
                                        break
                        if ticks_seen != breakpoint:
                            raise RuntimeError(
                                f"subscriber {idx} received {ticks_seen} ticks "
                                f"before stream ended, expected {breakpoint}"
                            )
                        if not record["before_seqs"]:
                            raise RuntimeError(
                                f"subscriber {idx} received no events before disconnect"
                            )
                        record["last_seq_before_disconnect"] = record["before_seqs"][-1]
                    except BaseException as exc:  # pragma: no cover - defensive
                        record["errors"].append(f"{type(exc).__name__}: {exc}")
                        subscribe_barrier.abort()
                        disconnect_barrier.abort()

                launch_order = list(range(subscribers))
                random.Random(seed).shuffle(launch_order)
                initial_threads: list[tuple[int, threading.Thread]] = []
                for idx in launch_order:
                    thread = threading.Thread(
                        target=initial_subscriber,
                        args=(idx,),
                        name=f"exp73-sub-{group}-{idx}-initial",
                        daemon=True,
                    )
                    thread.start()
                    initial_threads.append((idx, thread))
                for idx, thread in initial_threads:
                    thread.join(timeout=join_timeout)
                    if thread.is_alive():
                        subscriber_records[idx]["errors"].append(
                            "initial subscriber thread did not finish in time"
                        )
                        disconnect_barrier.abort()

                # Events produced while all subscribers are disconnected.
                for tick_index in range(breakpoint, breakpoint + disconnect_ticks):
                    _append_tick(service, run_id, tick_index, "disconnect")

                # Phase 2: all subscribers reconnect together with their cursor
                # (cursor group) or without any cursor (control group).
                reconnect_barrier = threading.Barrier(subscribers)
                ready_cond = threading.Condition()
                ready_count = 0

                def mark_ready() -> None:
                    nonlocal ready_count
                    with ready_cond:
                        ready_count += 1
                        ready_cond.notify_all()

                def reconnect_subscriber(idx: int) -> None:
                    record = subscriber_records[idx]
                    marked = False

                    def mark_once() -> None:
                        nonlocal marked
                        if marked:
                            return
                        marked = True
                        mark_ready()

                    try:
                        reconnect_barrier.wait(timeout=barrier_timeout)
                        started = time.perf_counter()
                        headers: dict[str, str] = {}
                        if group == "cursor":
                            cursor_seq = record["last_seq_before_disconnect"]
                            if cursor_seq is None:
                                raise RuntimeError("missing Last-Event-ID cursor")
                            headers["Last-Event-ID"] = str(cursor_seq)
                        with client.stream(
                                "GET",
                                f"/runs/{run_id}/events",
                                headers=headers,
                        ) as response:
                            if response.status_code != 200:
                                raise RuntimeError(
                                    "reconnect stream "
                                    f"{_status_detail(response)}"
                                )
                            mark_once()
                            for frame in _iter_sse(response):
                                if "comment" in frame:
                                    continue
                                seq = int(frame["id"])
                                now = time.perf_counter()
                                record["reconnect_seqs"].append(seq)
                                last_before = record["last_seq_before_disconnect"]
                                if (
                                    last_before is not None
                                    and seq > last_before
                                    and record["first_replay_ms"] is None
                                ):
                                    record["first_replay_ms"] = (
                                        now - started
                                    ) * 1000.0
                        record["stream_end_ms"] = (
                            time.perf_counter() - started
                        ) * 1000.0
                    except BaseException as exc:  # pragma: no cover - defensive
                        record["errors"].append(f"{type(exc).__name__}: {exc}")
                        reconnect_barrier.abort()
                    finally:
                        mark_once()

                def produce_remaining() -> None:
                    with ready_cond:
                        deadline = time.monotonic() + barrier_timeout
                        while ready_count < subscribers:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                producer_errors.append(
                                    "timed out waiting for reconnect streams "
                                    f"({ready_count}/{subscribers})"
                                )
                                break
                            ready_cond.wait(timeout=remaining)
                    try:
                        for tick_index in range(
                            breakpoint + disconnect_ticks, tick_total
                        ):
                            _append_tick(service, run_id, tick_index, "reconnect")
                    except BaseException as exc:  # pragma: no cover - defensive
                        producer_errors.append(f"{type(exc).__name__}: {exc}")
                    finally:
                        runner.release.set()

                reconnect_order = list(range(subscribers))
                random.Random(seed + 1).shuffle(reconnect_order)
                reconnect_threads: list[tuple[int, threading.Thread]] = []
                for idx in reconnect_order:
                    thread = threading.Thread(
                        target=reconnect_subscriber,
                        args=(idx,),
                        name=f"exp73-sub-{group}-{idx}-reconnect",
                        daemon=True,
                    )
                    thread.start()
                    reconnect_threads.append((idx, thread))
                producer = threading.Thread(
                    target=produce_remaining,
                    name=f"exp73-producer-{group}",
                    daemon=True,
                )
                producer.start()
                for idx, thread in reconnect_threads:
                    thread.join(timeout=join_timeout)
                    if thread.is_alive():
                        subscriber_records[idx]["errors"].append(
                            "reconnect subscriber thread did not finish in time"
                        )
                        runner.release.set()
                producer.join(timeout=join_timeout)
                if producer.is_alive():
                    producer_errors.append("producer thread did not finish in time")
                    runner.release.set()

                total_events = int(service.latest_event_seq(run_id))
            tier_end = time.perf_counter()
        finally:
            runner.release.set()
            if producer is not None and producer.is_alive():
                producer.join(timeout=5.0)
        tier_elapsed_ms = (tier_end - tier_start) * 1000.0

        expected = set(range(1, total_events + 1))
        per_subscriber: list[dict[str, Any]] = []
        all_errors: list[str] = list(producer_errors)
        error_count = len(producer_errors)
        for record in subscriber_records:
            before_seqs = record["before_seqs"]
            reconnect_seqs = record["reconnect_seqs"]
            combined_seqs = before_seqs + reconnect_seqs
            seen: set[int] = set()
            duplicates = 0
            for seq in combined_seqs:
                if seq in seen:
                    duplicates += 1
                else:
                    seen.add(seq)
            out_of_order = sum(
                1
                for previous, current in zip(combined_seqs, combined_seqs[1:])
                if current <= previous
            )
            lost = len(expected - seen)
            complete = seen == expected
            first_replay_ms = record["first_replay_ms"]
            stream_end_ms = record["stream_end_ms"]
            subscriber_errors = list(record["errors"])
            if first_replay_ms is None:
                subscriber_errors.append(
                    "no reconnect event after the disconnect cursor"
                )
            if stream_end_ms is None:
                subscriber_errors.append("reconnect stream did not finish")
            if subscriber_errors:
                all_errors.extend(
                    f"subscriber {record['subscriber']}: {message}"
                    for message in subscriber_errors
                )
            error_count += len(subscriber_errors)
            per_subscriber.append(
                {
                    "subscriber": record["subscriber"],
                    "last_seq_before_disconnect": record[
                        "last_seq_before_disconnect"
                    ],
                    "received_before_disconnect": len(before_seqs),
                    "received_after_reconnect": len(reconnect_seqs),
                    "received_frames": len(combined_seqs),
                    "received_distinct": len(seen),
                    "lost": lost,
                    "duplicates": duplicates,
                    "out_of_order": out_of_order,
                    "complete": complete,
                    "first_replay_ms": (
                        round(first_replay_ms, 3)
                        if first_replay_ms is not None
                        else None
                    ),
                    "stream_end_ms": (
                        round(stream_end_ms, 3)
                        if stream_end_ms is not None
                        else None
                    ),
                    "errors": subscriber_errors,
                }
            )

        lost_values = [item["lost"] for item in per_subscriber]
        duplicate_values = [item["duplicates"] for item in per_subscriber]
        out_of_order_values = [item["out_of_order"] for item in per_subscriber]
        replay_values = [
            item["first_replay_ms"]
            for item in per_subscriber
            if item["first_replay_ms"] is not None
        ]
        stream_end_values = [
            item["stream_end_ms"]
            for item in per_subscriber
            if item["stream_end_ms"] is not None
        ]

        return {
            "group": group,
            "subscribers": subscribers,
            "total_events": total_events,
            "subscribers_complete": sum(
                1 for item in per_subscriber if item["complete"]
            ),
            "all_complete": all(item["complete"] for item in per_subscriber),
            "lost": {
                "sum": sum(lost_values),
                "max": max(lost_values) if lost_values else 0,
            },
            "duplicates": {
                "sum": sum(duplicate_values),
                "max": max(duplicate_values) if duplicate_values else 0,
            },
            "out_of_order": {
                "sum": sum(out_of_order_values),
                "max": max(out_of_order_values) if out_of_order_values else 0,
            },
            "first_replay_ms": _time_stats(replay_values),
            "stream_end_ms": _time_stats(stream_end_values),
            "elapsed_ms": round(tier_elapsed_ms, 3),
            "error_count": error_count,
            "errors": all_errors,
            "per_subscriber": per_subscriber,
        }


def _aggregate_group(group_tiers: list[dict[str, Any]]) -> dict[str, Any]:
    per_subscriber = [
        item for tier in group_tiers for item in tier["per_subscriber"]
    ]
    lost_values = [item["lost"] for item in per_subscriber]
    duplicate_values = [item["duplicates"] for item in per_subscriber]
    out_of_order_values = [item["out_of_order"] for item in per_subscriber]
    replay_values = [
        item["first_replay_ms"]
        for item in per_subscriber
        if item["first_replay_ms"] is not None
    ]
    return {
        "tiers": len(group_tiers),
        "subscribers_total": len(per_subscriber),
        "subscribers_complete": sum(
            1 for item in per_subscriber if item["complete"]
        ),
        "all_complete": all(item["complete"] for item in per_subscriber),
        "lost": {
            "sum": sum(lost_values),
            "max": max(lost_values) if lost_values else 0,
        },
        "duplicates": {
            "sum": sum(duplicate_values),
            "max": max(duplicate_values) if duplicate_values else 0,
        },
        "out_of_order": {
            "sum": sum(out_of_order_values),
            "max": max(out_of_order_values) if out_of_order_values else 0,
        },
        "first_replay_ms": _time_stats(replay_values),
        "error_count": sum(tier["error_count"] for tier in group_tiers),
        "elapsed_ms_sum": round(
            sum(tier["elapsed_ms"] for tier in group_tiers), 3
        ),
    }


def run_experiment(
        *,
        subscribers: Iterable[int] = DEFAULT_SUBSCRIBERS,
        seed: int = DEFAULT_SEED,
        ticks: int = DEFAULT_TICK_TOTAL,
        breakpoint: int = DEFAULT_BREAKPOINT,
        disconnect_ticks: int = DEFAULT_DISCONNECT_TICKS,
        groups: Iterable[str] = GROUPS,
        event_buffer_size: int = DEFAULT_EVENT_BUFFER_SIZE,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
) -> dict[str, Any]:
    """Run all subscriber tiers and return the raw result document."""

    subscriber_list = [int(value) for value in subscribers]
    if not subscriber_list:
        raise ValueError("subscribers must not be empty")
    if any(value < 1 for value in subscriber_list):
        raise ValueError("subscribers must be positive integers")
    if len(set(subscriber_list)) != len(subscriber_list):
        raise ValueError("subscribers must be distinct")
    group_list = list(groups)
    if not group_list:
        raise ValueError("groups must not be empty")
    if any(group not in GROUPS for group in group_list):
        raise ValueError(f"groups must be a subset of {GROUPS}")
    if len(set(group_list)) != len(group_list):
        raise ValueError("groups must be distinct")
    if ticks < 1 or disconnect_ticks < 0:
        raise ValueError("ticks must be positive and disconnect_ticks non-negative")
    if not (0 < breakpoint <= ticks - disconnect_ticks):
        raise ValueError(
            "breakpoint must satisfy 0 < breakpoint <= ticks - disconnect_ticks"
        )

    tiers: list[dict[str, Any]] = []
    group_tiers: dict[str, list[dict[str, Any]]] = {
        group: [] for group in group_list
    }
    for count in subscriber_list:
        tier_start = time.perf_counter()
        tier_groups: dict[str, Any] = {}
        for group in group_list:
            group_result = _run_tier(
                subscribers=count,
                group=group,
                seed=seed,
                tick_total=ticks,
                breakpoint=breakpoint,
                disconnect_ticks=disconnect_ticks,
                event_buffer_size=event_buffer_size,
                poll_interval=poll_interval,
                heartbeat_interval=heartbeat_interval,
            )
            tier_groups[group] = group_result
            group_tiers[group].append(group_result)
        tier_elapsed_ms = (time.perf_counter() - tier_start) * 1000.0
        tiers.append(
            {
                "subscribers": count,
                "elapsed_ms": round(tier_elapsed_ms, 3),
                "groups": tier_groups,
            }
        )

    aggregates = {
        group: _aggregate_group(group_tiers[group]) for group in group_list
    }

    return {
        "experiment": "exp73-sse-concurrent-recovery",
        "title": "#73 D3 concurrent SSE multi-subscriber disconnect/recovery",
        "level": (
            "Real FastAPI app + temporary SQLite durable event store, streamed via "
            "Starlette TestClient (ASGI layer, not a real TCP socket); gated fake "
            "runner; concurrent subscriber threads share one TestClient portal; "
            "no real network or model calls."
        ),
        "seed": seed,
        "semantics": {
            "cursor": (
                "Every subscriber reconnects with Last-Event-ID equal to the last "
                "seq it received before disconnecting; the server resumes after "
                "that cursor."
            ),
            "control": (
                "Every subscriber reconnects with neither Last-Event-ID nor after; "
                "the server cursor defaults to 0 and replays from the retention "
                "window start, so events received before disconnect are duplicated "
                "(same convention as exp66/sse_recovery.py)."
            ),
        },
        "definitions": {
            "breakpoint": (
                "Number of custom.tick events each subscriber must receive before "
                "all subscribers disconnect simultaneously."
            ),
            "received_before_disconnect": (
                "Event frames received by a subscriber on its first stream."
            ),
            "received_after_reconnect": (
                "Event frames received by a subscriber on its reconnect stream."
            ),
            "received_distinct": (
                "Distinct expected seqs received across both connections (最终收齐数); "
                "expected is 1..total_events."
            ),
            "lost": (
                "Seqs in 1..total_events never received across both connections."
            ),
            "duplicates": (
                "Occurrences of a seq already received earlier (across both "
                "connections)."
            ),
            "out_of_order": (
                "Adjacent pairs with seq <= previous seq in a subscriber's combined "
                "reception order (first stream then reconnect stream)."
            ),
            "complete": "Received seq set equals 1..total_events.",
            "first_replay_ms": (
                "Milliseconds from reconnect initiation (just after the reconnect "
                "barrier releases, before GET) until that subscriber receives its "
                "first event with seq > its last seq before disconnect."
            ),
            "stream_end_ms": (
                "Milliseconds from reconnect initiation until the subscriber's "
                "reconnect SSE stream ends."
            ),
            "elapsed_ms_group": (
                "Wall-clock milliseconds for one group case, from just before "
                "POST /runs until all reconnect streams closed and TestClient exited."
            ),
            "elapsed_ms_tier": (
                "Wall-clock milliseconds for running all groups of one subscriber "
                "tier."
            ),
            "first_replay_percentiles": (
                "Nearest-rank percentile across subscribers of that tier/group."
            ),
            "error_count": (
                "Count of recorded subscriber/producer/orchestration errors."
            ),
        },
        "parameters": {
            "subscriber_tiers": subscriber_list,
            "seed": seed,
            "tick_total": ticks,
            "breakpoint": breakpoint,
            "disconnect_ticks": disconnect_ticks,
            "groups": group_list,
            "event_buffer_size": event_buffer_size,
            "poll_interval": poll_interval,
            "heartbeat_interval": heartbeat_interval,
            "tick_event_type": TICK_EVENT_TYPE,
            "cases": len(subscriber_list) * len(group_list),
        },
        "tiers": tiers,
        "aggregates": aggregates,
    }


def write_results(results: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _summary(results: dict[str, Any]) -> dict[str, Any]:
    tiers_summary = []
    for tier in results["tiers"]:
        groups_summary: dict[str, Any] = {}
        for group, group_result in tier["groups"].items():
            groups_summary[group] = {
                key: value
                for key, value in group_result.items()
                if key not in {"per_subscriber", "errors"}
            }
        tiers_summary.append(
            {
                "subscribers": tier["subscribers"],
                "elapsed_ms": tier["elapsed_ms"],
                "groups": groups_summary,
            }
        )
    return {
        "experiment": results["experiment"],
        "seed": results["seed"],
        "parameters": results["parameters"],
        "tiers": tiers_summary,
        "aggregates": results["aggregates"],
    }


def print_summary(results: dict[str, Any]) -> None:
    print(json.dumps(_summary(results), ensure_ascii=False, indent=2))


def _parse_subscribers(raw: str) -> list[int]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError(
            "subscribers must be a comma-separated list of integers"
        )
    try:
        parsed = [int(value) for value in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "subscribers must contain integers"
        ) from exc
    if any(value < 1 for value in parsed):
        raise argparse.ArgumentTypeError("subscribers must be positive")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="#73 D3 concurrent SSE multi-subscriber disconnect/recovery experiment"
    )
    parser.add_argument(
        "--subscribers",
        type=_parse_subscribers,
        default=list(DEFAULT_SUBSCRIBERS),
        help=(
            "comma-separated subscriber-count tiers (default 10,25; "
            "50 is rejected by production 429 concurrency limiting)"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="fixed seed for thread order"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUTPUT, help="JSON output path"
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=DEFAULT_TICK_TOTAL,
        help="total custom.tick events per run",
    )
    parser.add_argument(
        "--breakpoint",
        type=int,
        default=DEFAULT_BREAKPOINT,
        help="ticks each subscriber receives before disconnecting",
    )
    parser.add_argument(
        "--disconnect-ticks",
        type=int,
        default=DEFAULT_DISCONNECT_TICKS,
        help="ticks appended while all subscribers are disconnected",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = run_experiment(
        subscribers=args.subscribers,
        seed=args.seed,
        ticks=args.ticks,
        breakpoint=args.breakpoint,
        disconnect_ticks=args.disconnect_ticks,
    )
    write_results(results, args.out)
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())