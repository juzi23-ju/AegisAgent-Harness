"""Experiment #68: concurrent duplicate submission ablation (service layer).

Runs two isolated groups against the real ``ExecutionService`` with a fake
runner, an independent temporary SQLite database per group, no real model or
network calls:

* ``experiment``: every submission in a round shares one ``idempotency_key``
  (existing ``submit()`` idempotency enabled).
* ``baseline``: ablation baseline only -- each submission gets a unique
  ``idempotency_key`` at the experiment-script layer, equivalent to no
  deduplication.  This is not pre-optimization historical data.

Importable API: ``run_experiment(rounds=20, concurrency=25, seed=20261223)``
returns the result dict; CLI prints JSON and optionally writes ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegis_agent.service import ExecutionService  # noqa: E402

DEFAULT_ROUNDS = 20
DEFAULT_CONCURRENCY = 25
DEFAULT_SEED = 20261223
FAKE_AGENT_DELAY_SECONDS = 0.005
PAYLOAD: dict[str, Any] = {
    "experiment": "exp68-concurrent-duplicate",
    "payload": "same-payload",
}
TERMINAL_WAIT_TIMEOUT_SECONDS = 30.0
TERMINAL_POLL_INTERVAL_SECONDS = 0.001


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
            "content": f"exp68:{digest[:16]}",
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


def _percentile(values: list[float], percentile: float) -> float | None:
    """Nearest-rank percentile: rank = ceil(p/100 * n), 1-based."""

    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    index = min(len(ordered) - 1, rank - 1)
    return ordered[index]


def _idempotency_key(
        group: str,
        round_index: int,
        submission_index: int,
        concurrency: int,
        seed: int,
) -> str:
    if group == "experiment":
        return f"exp68-idem-r{round_index}-seed{seed}"
    return (
        f"exp68-ablation-r{round_index}-s{submission_index}-"
        f"c{concurrency}-seed{seed}"
    )


def _run_round(
        service: ExecutionService,
        agent: FakeAgent,
        *,
        group: str,
        round_index: int,
        concurrency: int,
        seed: int,
        payload: Any,
) -> dict[str, Any]:
    round_start = time.perf_counter()
    barrier = threading.Barrier(concurrency)
    side_effects_before = agent.side_effects

    def submit_once(submission_index: int) -> dict[str, Any]:
        key = _idempotency_key(
            group, round_index, submission_index, concurrency, seed
        )
        barrier.wait()
        started = time.perf_counter()
        try:
            record = service.submit(payload, idempotency_key=key)
            final = service.wait_for_terminal(
                record.id,
                timeout=TERMINAL_WAIT_TIMEOUT_SECONDS,
                poll_interval=TERMINAL_POLL_INTERVAL_SECONDS,
            )
            ended = time.perf_counter()
            return {
                "key": key,
                "run_id": getattr(record, "id", None),
                "status": (
                    _status_value(final.status)
                    if final is not None
                    else "missing"
                ),
                "content": _extract_content(final),
                "latency_ms": (ended - started) * 1000.0,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - recorded as raw experiment data
            ended = time.perf_counter()
            return {
                "key": key,
                "run_id": None,
                "status": "error",
                "content": None,
                "latency_ms": (ended - started) * 1000.0,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(
            max_workers=concurrency,
            thread_name_prefix=f"exp68-{group}-r{round_index}",
    ) as pool:
        futures = [
            pool.submit(submit_once, index)
            for index in range(concurrency)
        ]
        submission_results = [future.result() for future in futures]

    side_effects_after = agent.side_effects
    side_effects = side_effects_after - side_effects_before

    keys = [item["key"] for item in submission_results]
    returned_ids = [
        item["run_id"]
        for item in submission_results
        if item["run_id"] is not None
    ]
    unique_ids = sorted(set(returned_ids))
    key_counts = Counter(keys)
    same_key_duplicates = sum(
        count - 1 for count in key_counts.values() if count > 1
    )
    reused_run_id_submissions = len(returned_ids) - len(unique_ids)
    submission_statuses = Counter(
        item["status"] for item in submission_results
    )

    run_statuses: Counter[str] = Counter()
    for run_id in unique_ids:
        persisted = service.get(run_id)
        status = (
            _status_value(persisted.status)
            if persisted is not None
            else "missing"
        )
        run_statuses[status] += 1

    contents = [item["content"] for item in submission_results]
    distinct_contents = set(contents)
    content_consistent = (
        len(contents) == concurrency
        and None not in distinct_contents
        and len(distinct_contents) == 1
    )
    returned_run_ids_consistent = (
        len(returned_ids) == concurrency and len(unique_ids) == 1
    )
    latencies = [item["latency_ms"] for item in submission_results]

    round_elapsed_ms = (time.perf_counter() - round_start) * 1000.0
    p50 = _percentile(latencies, 50.0)
    p95 = _percentile(latencies, 95.0)
    return {
        "round": round_index,
        "submissions": len(submission_results),
        "unique_idempotency_keys": len(key_counts),
        "same_key_duplicate_submissions": same_key_duplicates,
        "reused_run_id_submissions": reused_run_id_submissions,
        "unique_runs": len(unique_ids),
        "side_effects": side_effects,
        "duplicate_side_effects": side_effects - 1,
        "statuses": dict(sorted(run_statuses.items())),
        "submission_statuses": dict(sorted(submission_statuses.items())),
        "succeeded": run_statuses.get("succeeded", 0),
        "failed": run_statuses.get("failed", 0),
        "returned_run_ids_consistent": returned_run_ids_consistent,
        "content_consistent": content_consistent,
        "distinct_contents": len(distinct_contents),
        "latency_p50_ms": round(p50, 3) if p50 is not None else None,
        "latency_p95_ms": round(p95, 3) if p95 is not None else None,
        "elapsed_ms": round(round_elapsed_ms, 3),
        "errors": [
            item["error"]
            for item in submission_results
            if item["error"] is not None
        ],
        # Internal fields used for aggregate statistics only.
        "_latencies": latencies,
        "_contents": contents,
        "_unique_ids": unique_ids,
    }


def _run_group(
        *,
        group: str,
        rounds: int,
        concurrency: int,
        seed: int,
        payload: Any,
) -> dict[str, Any]:
    idempotency_enabled = group == "experiment"
    agent = FakeAgent(seed=seed)
    # Note: tempfile.TemporaryDirectory uses mode 0o700, which on some Windows
    # Python builds creates an ACL that blocks creating the SQLite file; use
    # default-mode makedirs (same approach as tests/test_service_runs.py).
    tmp_dir = (
        Path(tempfile.gettempdir())
        / f"exp68-concurrent-duplicate-{group}-{uuid.uuid4().hex}"
    )
    os.makedirs(tmp_dir, exist_ok=True)
    service: ExecutionService | None = None
    try:
        db_path = tmp_dir / "runs.db"
        service = ExecutionService(
            db_path,
            runner=agent,
            max_workers=concurrency,
            max_active_runs=concurrency,
            max_queued_runs=max(64, concurrency * 4),
        )
        group_start = time.perf_counter()
        raw_rounds: list[dict[str, Any]] = []
        for round_index in range(1, rounds + 1):
            raw_rounds.append(
                _run_round(
                    service,
                    agent,
                    group=group,
                    round_index=round_index,
                    concurrency=concurrency,
                    seed=seed,
                    payload=payload,
                )
            )
        total_elapsed_ms = (
            time.perf_counter() - group_start
        ) * 1000.0
    finally:
        if service is not None:
            service.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_latencies: list[float] = []
    all_contents: list[str | None] = []
    all_unique_ids: set[str] = set()
    public_rounds: list[dict[str, Any]] = []
    for raw in raw_rounds:
        all_latencies.extend(raw.pop("_latencies"))
        all_contents.extend(raw.pop("_contents"))
        all_unique_ids.update(raw.pop("_unique_ids"))
        public_rounds.append(raw)

    total_submissions = sum(item["submissions"] for item in public_rounds)
    same_key_duplicates = sum(
        item["same_key_duplicate_submissions"] for item in public_rounds
    )
    reused_run_id_submissions = sum(
        item["reused_run_id_submissions"] for item in public_rounds
    )
    duplicate_same_payload = sum(
        max(0, item["submissions"] - 1) for item in public_rounds
    )
    total_unique_keys = sum(
        item["unique_idempotency_keys"] for item in public_rounds
    )
    unique_runs = len(all_unique_ids)
    total_side_effects = sum(
        item["side_effects"] for item in public_rounds
    )
    total_statuses: Counter[str] = Counter()
    total_submission_statuses: Counter[str] = Counter()
    for item in public_rounds:
        total_statuses.update(item["statuses"])
        total_submission_statuses.update(item["submission_statuses"])

    p50 = _percentile(all_latencies, 50.0)
    p95 = _percentile(all_latencies, 95.0)
    distinct_contents = set(all_contents)
    run_id_consistent_rounds = sum(
        1
        for item in public_rounds
        if item["returned_run_ids_consistent"]
    )
    content_consistent_rounds = sum(
        1 for item in public_rounds if item["content_consistent"]
    )
    sample_content = next(
        (content for content in all_contents if content is not None), None
    )

    return {
        "idempotency_enabled": idempotency_enabled,
        "mode": (
            "experiment_same_key_via_submit"
            if idempotency_enabled
            else "baseline_ablation_unique_key_per_submission"
        ),
        "note": (
            "实验组：每轮 25 个提交共用同一个 idempotency_key，走现有 submit()。"
            if idempotency_enabled
            else "消融基线：仅脚本层为每次提交生成唯一 idempotency_key，"
                 "其余条件与实验组一致；不是历史优化前数据。"
        ),
        "total_submissions": total_submissions,
        "unique_idempotency_keys": total_unique_keys,
        "same_key_duplicate_submissions": same_key_duplicates,
        "reused_run_id_submissions": reused_run_id_submissions,
        "duplicate_same_payload_submissions": duplicate_same_payload,
        "unique_runs": unique_runs,
        "side_effects": total_side_effects,
        "duplicate_side_effects": total_side_effects - rounds,
        "succeeded": total_statuses.get("succeeded", 0),
        "failed": total_statuses.get("failed", 0),
        "statuses": dict(sorted(total_statuses.items())),
        "submission_succeeded": total_submission_statuses.get("succeeded", 0),
        "submission_failed": total_submission_statuses.get("failed", 0),
        "submission_statuses": dict(sorted(total_submission_statuses.items())),
        "result_consistency": {
            "same_round_run_id_consistent_rounds": run_id_consistent_rounds,
            "all_rounds_run_id_consistent": (
                run_id_consistent_rounds == rounds
            ),
            "same_round_content_consistent_rounds": (
                content_consistent_rounds
            ),
            "all_rounds_content_consistent": (
                content_consistent_rounds == rounds
            ),
            "distinct_contents": len(distinct_contents),
            "sample_content": sample_content,
        },
        "latency_p50_ms": round(p50, 3) if p50 is not None else None,
        "latency_p95_ms": round(p95, 3) if p95 is not None else None,
        "latency_sample_count": len(all_latencies),
        "total_elapsed_ms": round(total_elapsed_ms, 3),
        "rounds": public_rounds,
    }


def run_experiment(
        rounds: int = DEFAULT_ROUNDS,
        concurrency: int = DEFAULT_CONCURRENCY,
        seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run both isolated groups and return the full JSON-serialisable result."""

    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or concurrency < 1
    ):
        raise ValueError("concurrency must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    payload_digest = _payload_digest(PAYLOAD, seed)
    experiment = _run_group(
        group="experiment",
        rounds=rounds,
        concurrency=concurrency,
        seed=seed,
        payload=PAYLOAD,
    )
    baseline = _run_group(
        group="baseline",
        rounds=rounds,
        concurrency=concurrency,
        seed=seed,
        payload=PAYLOAD,
    )
    return {
        "experiment": "exp68-concurrent-duplicate-ablation",
        "parameters": {
            "rounds": rounds,
            "concurrency": concurrency,
            "seed": seed,
            "fake_agent_delay_ms": FAKE_AGENT_DELAY_SECONDS * 1000.0,
            "payload": PAYLOAD,
            "payload_digest": payload_digest,
            "terminal_wait_timeout_seconds": TERMINAL_WAIT_TIMEOUT_SECONDS,
            "terminal_poll_interval_seconds": TERMINAL_POLL_INTERVAL_SECONDS,
            "percentile_method": "nearest-rank (ceil(p/100*n))",
            "fresh_sqlite_per_group": True,
        },
        "groups": {
            "experiment": experiment,
            "baseline": baseline,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #68: concurrent duplicate submission ablation "
            "(service layer, fake agent, temporary SQLite)."
        )
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=None, help="Write JSON result to path")
    args = parser.parse_args(argv)

    result = run_experiment(
        rounds=args.rounds,
        concurrency=args.concurrency,
        seed=args.seed,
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