"""Small smoke test for experiment #73 concurrency gradient."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.concurrency_gradient import run_experiment


def test_concurrency_gradient_small() -> None:
    result = run_experiment(levels=[10, 20], seed=20261223)
    gradient = result["gradient"]
    assert [item["concurrency"] for item in gradient] == [10, 20]
    for item in gradient:
        assert item["error_rate"] == 0.0
        assert item["errors"] == 0
        assert item["unique_runs"] == item["submissions"]
    same_key = result["same_key_comparison"]["groups"]["same_key"]
    assert same_key["unique_runs"] == 1
    assert same_key["side_effects"] == 1
    assert same_key["duplicate_side_effects"] == 0