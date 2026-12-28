"""Tests for experiment #68 concurrent duplicate submission ablation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.concurrent_duplicate import run_experiment  # noqa: E402


def test_concurrent_duplicate_ablation_small():
    rounds = 3
    concurrency = 8
    seed = 20261223
    result = run_experiment(
        rounds=rounds, concurrency=concurrency, seed=seed
    )

    assert result["parameters"]["rounds"] == rounds
    assert result["parameters"]["concurrency"] == concurrency
    assert result["parameters"]["seed"] == seed

    experiment = result["groups"]["experiment"]
    baseline = result["groups"]["baseline"]

    # Experiment group (idempotency enabled): one unique run per round,
    # duplicate submissions reuse it and cause no duplicate side effects.
    assert experiment["total_submissions"] == rounds * concurrency
    assert experiment["same_key_duplicate_submissions"] == (
        rounds * (concurrency - 1)
    )
    assert experiment["unique_runs"] == rounds
    assert experiment["side_effects"] == rounds
    assert experiment["duplicate_side_effects"] == 0
    assert experiment["succeeded"] == rounds
    assert experiment["failed"] == 0
    assert experiment["result_consistency"]["all_rounds_run_id_consistent"]
    assert experiment["result_consistency"]["all_rounds_content_consistent"]

    # Ablation baseline (unique key per submission): every submission creates
    # its own run and executes its own side effect.
    assert baseline["total_submissions"] == rounds * concurrency
    assert baseline["same_key_duplicate_submissions"] == 0
    assert baseline["unique_runs"] == rounds * concurrency
    assert baseline["side_effects"] == rounds * concurrency
    assert baseline["duplicate_side_effects"] > 0
    assert baseline["duplicate_side_effects"] == (
        rounds * concurrency - rounds
    )
    assert baseline["succeeded"] == rounds * concurrency
    assert baseline["failed"] == 0
    assert baseline["result_consistency"]["all_rounds_content_consistent"]

    # Per-round detail supports recomputing the aggregate counts.
    for group in (experiment, baseline):
        assert len(group["rounds"]) == rounds
        round_numbers = [item["round"] for item in group["rounds"]]
        assert round_numbers == list(range(1, rounds + 1))
        assert sum(
            item["unique_runs"] for item in group["rounds"]
        ) == group["unique_runs"]
        assert sum(
            item["side_effects"] for item in group["rounds"]
        ) == group["side_effects"]
        for item in group["rounds"]:
            assert item["statuses"] == {"succeeded": item["unique_runs"]}