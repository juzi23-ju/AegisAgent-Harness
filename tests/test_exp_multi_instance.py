"""Tests for experiment #73 D2 multi-instance idempotency/state consistency."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.multi_instance import (
    COLD_START_ROUNDS,
    DEFAULT_SEED,
    run_experiment,
)


def test_multi_instance_idempotency_small() -> None:
    result = run_experiment(per_process=10, seed=DEFAULT_SEED)
    json.dumps(result, ensure_ascii=False)

    same_key = result["scenarios"]["same_key"]
    assert same_key["unique_runs"] == 1
    assert same_key["duplicate_side_effects"] == 0
    assert same_key["side_effects"] == 1
    assert same_key["returned_run_ids_consistent"] is True
    assert same_key["content_consistent_across_submissions"] is True
    assert same_key["errors_count"] == 0
    assert same_key["db_preinitialized"] is True
    assert same_key["construct_retries"] >= 0
    assert same_key["error_samples"] == []

    different_keys = result["scenarios"]["different_keys"]
    assert different_keys["unique_runs"] == 20
    assert different_keys["side_effects"] == 20
    assert different_keys["duplicate_side_effects"] == 0
    assert different_keys["errors_count"] == 0
    assert different_keys["db_preinitialized"] is True
    assert different_keys["error_samples"] == []

    mixed = result["scenarios"]["mixed"]
    assert mixed["unique_runs"] == 11
    assert mixed["unique_idempotency_keys"] == 11
    assert mixed["side_effects"] == 11
    assert mixed["duplicate_side_effects"] == 0
    assert mixed["errors_count"] == 0
    assert mixed["db_preinitialized"] is True
    assert mixed["error_samples"] == []

    consistency = result["scenarios"]["state_consistency"]
    assert consistency["consistent"] is True
    assert consistency["runs_compared"] == 1
    assert consistency["mismatch_count"] == 0

    # Cold start race: real boundary evidence, do not assert failures == 0.
    cold = result["scenarios"]["cold_start_race"]
    assert cold["rounds"] == COLD_START_ROUNDS
    assert cold["success_rounds"] + cold["failure_rounds"] == cold["rounds"]
    assert cold["success_plus_failure_equals_rounds"] is True
    detail = cold["rounds_detail"]
    assert len(detail) == cold["rounds"]
    assert cold["success_rounds"] == sum(
        1 for item in detail if item["status"] == "success"
    )
    assert cold["failure_rounds"] == sum(
        1 for item in detail if item["status"] == "failure"
    )
    assert cold["database_locked_failure_rounds"] <= cold["failure_rounds"]
    assert cold["errors_count"] == sum(
        cold["failure_stage_process_counts"].values()
    )
    assert isinstance(cold["error_samples"], list)


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-q"]))