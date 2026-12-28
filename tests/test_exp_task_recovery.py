"""Small-scale assertions for the #65 D3 task-recovery experiment script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "task_recovery.py"
)


def _load_experiment():
    spec = importlib.util.spec_from_file_location("exp65_task_recovery", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_task_recovery_ablation_small_scale():
    experiment = _load_experiment()
    n = 6
    k = 2
    results = experiment.run_experiment(
        n=n,
        crash_points=[k],
        rounds=2,
        step_sleep_ms=20,
        lease_seconds=0.4,
    )
    rounds = results["rounds"]
    assert len(rounds) == 4

    group_a = [item for item in rounds if item["group"] == "A"]
    group_b = [item for item in rounds if item["group"] == "B"]
    assert len(group_a) == 2 and len(group_b) == 2

    for item in group_b:
        assert item["crash_after_k"] == k
        assert item["total_steps"] == n
        assert item["completed_before_crash"] == k
        assert item["repeated_steps"] == 0
        assert item["duplicate_side_effects"] == 0
        assert item["final_status"] == "succeeded"
        assert item["result_correct"] is True
        assert item["recovery_ms"] > 0
        assert item["total_ms"] > 0

    for item in group_a:
        assert item["crash_after_k"] == k
        assert item["total_steps"] == n
        assert item["completed_before_crash"] == k
        assert item["repeated_steps"] == k
        assert item["duplicate_side_effects"] == k
        assert item["final_status"] == "succeeded"
        assert item["result_correct"] is True
        assert item["recovery_ms"] > 0
        assert item["total_ms"] > 0

    comparison = results["summary"]["comparison"]
    assert comparison["total_repeated_steps"] == {"A": 2 * k, "B": 0}
    assert comparison["total_duplicate_side_effects"] == {"A": 2 * k, "B": 0}
    assert comparison["correct_rate"] == {"A": 1.0, "B": 1.0}