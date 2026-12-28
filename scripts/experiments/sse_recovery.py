"""#66 SSE disconnect/resume ablation experiment (D2 baseline).

Runs real FastAPI app instances backed by temporary SQLite event stores through
Starlette's TestClient (ASGI, not a real TCP socket) with a gated fake runner.
Group A reconnects without a cursor (no ``Last-Event-ID`` and no ``after``);
group B reconnects with ``Last-Event-ID`` set to the last seq received before
the disconnect.

This is an ablation/control baseline, not a measurement of a historical version
and not a test of loss in a non-durable pub/sub system.
"""

from __future__ import annotations

import argparse
import json
import os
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

# Fixed report parameters (overridable via CLI for ad-hoc runs).
DEFAULT_TICK_TOTAL = 60
DEFAULT_BREAKPOINTS = (10, 25, 40)  # ticks received before disconnect
DEFAULT_ROUNDS = 3
DEFAULT_DISCONNECT_TICKS = 10
DEFAULT_EVENT_BUFFER_SIZE = 1000
DEFAULT_POLL_INTERVAL = 0.01
DEFAULT_HEARTBEAT_INTERVAL = 30.0
DEFAULT_OUTPUT = Path("docs/experiments/sse-recovery.json")
TICK_EVENT_TYPE = "custom.tick"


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
        {"experiment": "exp66", "tick": tick_index, "phase": phase},
    )
    if event is None:
        raise RuntimeError(f"append_event returned None for tick {tick_index}")
    return int(event.seq)


def _run_case(
        *,
        group: str,
        breakpoint: int,
        round_index: int,
        tick_total: int,
        disconnect_ticks: int,
        event_buffer_size: int = DEFAULT_EVENT_BUFFER_SIZE,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
) -> dict[str, Any]:
    """Run one A or B round with an independent app/db/run."""

    if group not in {"A", "B"}:
        raise ValueError("group must be 'A' or 'B'")
    if not (0 < breakpoint <= tick_total - disconnect_ticks):
        raise ValueError(
            "breakpoint must satisfy 0 < breakpoint <= tick_total - disconnect_ticks"
        )

    runner = GatedRunner()
    producer: threading.Thread | None = None
    with _temp_dir("aegis-agent-exp66-") as tmp_path:
        db_path = tmp_path / "runs.db"
        app = create_app(
            db_path,
            runner=runner,
            heartbeat_interval=heartbeat_interval,
            poll_interval=poll_interval,
            event_buffer_size=event_buffer_size,
        )
        try:
            with StreamingTestClient(app) as client:
                created = client.post(
                    "/runs",
                    json={"input": f"exp66-{group}-bp{breakpoint}-r{round_index}"},
                )
                if created.status_code != 202:
                    raise RuntimeError(f"POST /runs failed: {created.status_code} {created.text}")
                run_id = created.json()["id"]
                if not runner.started.wait(timeout=30.0):
                    raise RuntimeError("gated runner did not start")

                service = app.state.service

                # Produce only the breakpoint's worth of ticks before client 1 disconnects.
                for tick_index in range(breakpoint):
                    _append_tick(service, run_id, tick_index, "before_disconnect")

                before_frames: list[dict[str, Any]] = []
                tick_frames_seen = 0
                with client.stream("GET", f"/runs/{run_id}/events") as response:
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"client1 stream status {response.status_code}"
                        )
                    for frame in _iter_sse(response):
                        if "comment" in frame:
                            continue
                        before_frames.append(frame)
                        if frame.get("event") == TICK_EVENT_TYPE:
                            tick_frames_seen += 1
                            if tick_frames_seen >= breakpoint:
                                break
                # Exiting the ``with`` block closes the stream: this is the disconnect.
                if tick_frames_seen != breakpoint:
                    raise RuntimeError("client1 did not receive all breakpoint ticks")
                before_seqs = [int(frame["id"]) for frame in before_frames]
                last_seq_before_disconnect = before_seqs[-1]

                # Events produced while the client is disconnected (fixed count).
                gap_seq_list = [
                    _append_tick(service, run_id, tick_index, "disconnect")
                    for tick_index in range(breakpoint, breakpoint + disconnect_ticks)
                ]
                gap_seqs = set(gap_seq_list)

                # Reconnect: group A has no cursor; group B uses Last-Event-ID.
                headers: dict[str, str] = {}
                if group == "B":
                    headers["Last-Event-ID"] = str(last_seq_before_disconnect)

                reconnect_started = time.perf_counter()
                reconnect_frames: list[dict[str, Any]] = []
                reconnect_seqs: list[int] = []
                first_replay_ms: float | None = None
                producer_errors: list[BaseException] = []
                producer_gate = threading.Event()

                def produce_remaining_and_release() -> None:
                    if not producer_gate.wait(timeout=30.0):
                        producer_errors.append(RuntimeError("producer gate timed out"))
                        runner.release.set()
                        return
                    try:
                        for tick_index in range(breakpoint + disconnect_ticks, tick_total):
                            _append_tick(service, run_id, tick_index, "reconnect")
                    except BaseException as exc:  # pragma: no cover - defensive
                        producer_errors.append(exc)
                    finally:
                        runner.release.set()

                try:
                    with client.stream(
                            "GET",
                            f"/runs/{run_id}/events",
                            headers=headers,
                    ) as response:
                        if response.status_code != 200:
                            raise RuntimeError(
                                f"reconnect stream status {response.status_code}"
                            )
                        producer = threading.Thread(
                            target=produce_remaining_and_release,
                            name="exp66-producer",
                            daemon=True,
                        )
                        producer.start()
                        producer_gate.set()
                        for frame in _iter_sse(response):
                            if "comment" in frame:
                                continue
                            seq = int(frame["id"])
                            now = time.perf_counter()
                            reconnect_frames.append(frame)
                            reconnect_seqs.append(seq)
                            if seq > last_seq_before_disconnect and first_replay_ms is None:
                                first_replay_ms = (now - reconnect_started) * 1000.0
                    stream_end = time.perf_counter()
                    if producer is not None:
                        producer.join(timeout=30.0)
                        if producer.is_alive():
                            raise RuntimeError("producer thread did not finish")
                    if producer_errors:
                        raise producer_errors[0]
                finally:
                    runner.release.set()

                stream_end_ms = (stream_end - reconnect_started) * 1000.0
                total_events = int(service.latest_event_seq(run_id))

            # Client/TestClient context exit happens above; all records are computed below.
            combined_seqs = before_seqs + reconnect_seqs
            expected = set(range(1, total_events + 1))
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
            gap_events_recovered = len(gap_seqs & set(reconnect_seqs))

            if first_replay_ms is None:
                raise RuntimeError("no reconnect event after the disconnect cursor")

            return {
                "group": group,
                "breakpoint": breakpoint,
                "breakpoint_last_seq": last_seq_before_disconnect,
                "round": round_index,
                "total_events": total_events,
                "received_before_disconnect": len(before_seqs),
                "gap_events_produced": len(gap_seq_list),
                "received_after_reconnect": len(reconnect_seqs),
                "gap_events_recovered": gap_events_recovered,
                "lost": lost,
                "duplicates": duplicates,
                "out_of_order": out_of_order,
                "complete": complete,
                "first_replay_ms": round(first_replay_ms, 3),
                "stream_end_ms": round(stream_end_ms, 3),
            }
        finally:
            runner.release.set()
            if producer is not None and producer.is_alive():
                producer.join(timeout=2.0)


COUNT_FIELDS = (
    "total_events",
    "received_before_disconnect",
    "gap_events_produced",
    "received_after_reconnect",
    "gap_events_recovered",
    "lost",
    "duplicates",
    "out_of_order",
)
TIME_FIELDS = ("first_replay_ms", "stream_end_ms")


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    aggregates: dict[str, Any] = {}
    for group in ("A", "B"):
        group_records = [record for record in records if record["group"] == group]
        if not group_records:
            continue
        group_agg: dict[str, Any] = {
            "rounds": len(group_records),
            "complete_all": all(record["complete"] for record in group_records),
        }
        for field in COUNT_FIELDS:
            values = [record[field] for record in group_records]
            group_agg[field] = {
                "sum": sum(values),
                "mean": round(sum(values) / len(values), 3),
            }
        for field in TIME_FIELDS:
            values = [record[field] for record in group_records]
            group_agg[field] = {
                "mean": round(sum(values) / len(values), 3),
                "max": round(max(values), 3),
            }
        aggregates[group] = group_agg
    return aggregates


def run_experiment(
        *,
        ticks: int = DEFAULT_TICK_TOTAL,
        breakpoints: Iterable[int] = DEFAULT_BREAKPOINTS,
        rounds: int = DEFAULT_ROUNDS,
        disconnect_ticks: int = DEFAULT_DISCONNECT_TICKS,
) -> dict[str, Any]:
    """Run all A/B cases and return the raw result document."""

    breakpoint_list = [int(value) for value in breakpoints]
    if not breakpoint_list:
        raise ValueError("breakpoints must not be empty")
    if len(set(breakpoint_list)) != len(breakpoint_list):
        raise ValueError("breakpoints must be distinct")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if ticks < 1 or disconnect_ticks < 0:
        raise ValueError("ticks must be positive and disconnect_ticks non-negative")
    for breakpoint in breakpoint_list:
        if not (0 < breakpoint <= ticks - disconnect_ticks):
            raise ValueError(
                f"breakpoint {breakpoint} must satisfy "
                "0 < breakpoint <= ticks - disconnect_ticks"
            )

    records: list[dict[str, Any]] = []
    for breakpoint in breakpoint_list:
        for round_index in range(1, rounds + 1):
            for group in ("A", "B"):
                records.append(
                    _run_case(
                        group=group,
                        breakpoint=breakpoint,
                        round_index=round_index,
                        tick_total=ticks,
                        disconnect_ticks=disconnect_ticks,
                    )
                )

    return {
        "experiment": "exp66-sse-recovery-ablation",
        "title": "#66 D2 SSE disconnect/resume controlled ablation baseline",
        "level": (
            "Real FastAPI app + temporary SQLite durable event store, streamed via "
            "Starlette TestClient (ASGI); gated fake runner; no real TCP socket, "
            "no network/model calls."
        ),
        "baseline_note": (
            "Ablation/control baseline only. This is NOT a measurement of a historical "
            "version and NOT a measurement of loss in a non-durable pub/sub system."
        ),
        "semantics": {
            "A": (
                "Reconnect with neither Last-Event-ID nor after; server cursor defaults "
                "to 0 and replays from the retention window start."
            ),
            "B": (
                "Reconnect with Last-Event-ID equal to the last seq received before "
                "disconnect; server resumes after that cursor."
            ),
        },
        "definitions": {
            "breakpoint": (
                "Number of custom.tick events received by client 1 before disconnect; "
                "converted to the corresponding last received seq."
            ),
            "received_before_disconnect": "Event frames received by client 1 before its stream was closed.",
            "gap_events_produced": "custom.tick events appended while the client was disconnected.",
            "received_after_reconnect": "Event frames received on the reconnect stream (including duplicates for A).",
            "gap_events_recovered": "Distinct disconnect-period events received on reconnect (补发数).",
            "lost": "Seqs in 1..total_events never received across both connections.",
            "duplicates": "Occurrences of a seq already received earlier (across both connections).",
            "out_of_order": (
                "Adjacent pairs with seq <= previous seq in the combined reception order "
                "of client 1 followed by the reconnect client."
            ),
            "complete": "Received seq set equals 1..total_events.",
            "first_replay_ms": (
                "Milliseconds from reconnect initiation until the first event with "
                "seq > breakpoint_last_seq is received (first replayed/missed event)."
            ),
            "stream_end_ms": "Milliseconds from reconnect initiation until the reconnect SSE stream ends.",
        },
        "parameters": {
            "tick_total": ticks,
            "breakpoints": breakpoint_list,
            "rounds_per_breakpoint": rounds,
            "disconnect_ticks": disconnect_ticks,
            "event_buffer_size": DEFAULT_EVENT_BUFFER_SIZE,
            "poll_interval": DEFAULT_POLL_INTERVAL,
            "heartbeat_interval": DEFAULT_HEARTBEAT_INTERVAL,
            "tick_event_type": TICK_EVENT_TYPE,
            "cases_per_group": len(breakpoint_list) * rounds,
        },
        "records": records,
        "aggregates": _aggregate(records),
    }


def write_results(results: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _parse_breakpoints(raw: str) -> list[int]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("breakpoints must be a comma-separated list of integers")
    try:
        parsed = [int(value) for value in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("breakpoints must contain integers") from exc
    return parsed


def print_summary(results: dict[str, Any]) -> None:
    params = results["parameters"]
    print(
        "Parameters: ticks={tick_total}, breakpoints={breakpoints}, rounds={rounds_per_breakpoint}, "
        "disconnect_ticks={disconnect_ticks}, cases_per_group={cases_per_group}".format(**params)
    )
    for group in ("A", "B"):
        agg = results["aggregates"].get(group)
        if agg is None:
            continue
        print(
            f"Group {group}: rounds={agg['rounds']} "
            f"total_events(sum/mean)={agg['total_events']['sum']}/{agg['total_events']['mean']} "
            f"received_before(sum/mean)={agg['received_before_disconnect']['sum']}/{agg['received_before_disconnect']['mean']} "
            f"gap_produced(sum/mean)={agg['gap_events_produced']['sum']}/{agg['gap_events_produced']['mean']} "
            f"received_after(sum/mean)={agg['received_after_reconnect']['sum']}/{agg['received_after_reconnect']['mean']} "
            f"gap_recovered(sum/mean)={agg['gap_events_recovered']['sum']}/{agg['gap_events_recovered']['mean']} "
            f"lost(sum)={agg['lost']['sum']} duplicates(sum/mean)={agg['duplicates']['sum']}/{agg['duplicates']['mean']} "
            f"out_of_order(sum)={agg['out_of_order']['sum']} complete_all={agg['complete_all']} "
            f"first_replay_ms(mean/max)={agg['first_replay_ms']['mean']}/{agg['first_replay_ms']['max']} "
            f"stream_end_ms(mean/max)={agg['stream_end_ms']['mean']}/{agg['stream_end_ms']['max']}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="#66 SSE disconnect/resume A/B ablation experiment")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="JSON output path")
    parser.add_argument("--ticks", type=int, default=DEFAULT_TICK_TOTAL, help="total custom.tick events per run")
    parser.add_argument(
        "--breakpoints",
        type=_parse_breakpoints,
        default=list(DEFAULT_BREAKPOINTS),
        help="comma-separated tick counts received before disconnect",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="rounds per breakpoint")
    parser.add_argument(
        "--disconnect-ticks",
        type=int,
        default=DEFAULT_DISCONNECT_TICKS,
        help="ticks appended while disconnected",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = run_experiment(
        ticks=args.ticks,
        breakpoints=args.breakpoints,
        rounds=args.rounds,
        disconnect_ticks=args.disconnect_ticks,
    )
    write_results(results, args.output)
    print_summary(results)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
