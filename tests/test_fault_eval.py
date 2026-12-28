"""Self-check for scripts/fault_injection_eval.py (H6 stage-2).

Imports the evaluation script by path via importlib, runs a short 3-round
evaluation, and asserts the eight scenarios and their key invariants.
"""

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "fault_injection_eval.py"

EXPECTED_SCENARIOS = [
    "baseline",
    "timeout",
    "http_429",
    "http_5xx",
    "stream_break",
    "receipt_lost",
    "crash_after_approval",
    "restart_recovery",
]

METRIC_KEYS = {
    "scenario",
    "rounds",
    "success_rate",
    "avg_attempts",
    "side_effects",
    "duplicate_side_effects",
    "unknown_auto_retries",
    "recovery_ms_p50",
    "recovery_ms_p95",
}


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "fault_injection_eval", _SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fault_eval_rounds_smoke():
    module = _load_eval_module()
    results = module.run_eval(rounds=3, seed=20261222)

    assert len(results) == 8
    assert [item["scenario"] for item in results] == EXPECTED_SCENARIOS
    by_scenario = {item["scenario"]: item for item in results}
    for item in results:
        assert METRIC_KEYS <= set(item), item
        assert item["rounds"] == 3
        assert item["duplicate_side_effects"] == 0, item
        assert item["unknown_auto_retries"] == 0, item

    assert by_scenario["baseline"]["success_rate"] == 1.0
    assert by_scenario["http_429"]["success_rate"] == 1.0
    assert by_scenario["http_5xx"]["success_rate"] == 1.0
    assert by_scenario["http_429"]["avg_attempts"] > 1.0
    assert by_scenario["http_5xx"]["avg_attempts"] > 1.0
    assert by_scenario["timeout"]["success_rate"] == 0.0
    assert by_scenario["timeout"]["side_effects"] == 0
    assert by_scenario["stream_break"]["success_rate"] == 0.0
    assert by_scenario["stream_break"]["side_effects"] == 0
    assert by_scenario["receipt_lost"]["success_rate"] == 1.0
    assert by_scenario["crash_after_approval"]["success_rate"] == 1.0
    assert by_scenario["restart_recovery"]["success_rate"] == 1.0

    markdown = module.render_markdown(results, 3, 20261222)
    assert "H6" in markdown
    for scenario in EXPECTED_SCENARIOS:
        assert scenario in markdown