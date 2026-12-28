"""Tests for the #73 D3 concurrent SSE recovery experiment."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    REPO_ROOT / "scripts" / "experiments" / "sse_concurrent_recovery.py"
)


def _load_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        "exp73_sse_concurrent_recovery", MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cursor_group_concurrent_recovery_has_no_loss_duplicates_or_reordering():
    module = _load_module()
    results = module.run_experiment(subscribers=[5], seed=20261223)

    assert results["experiment"] == "exp73-sse-concurrent-recovery"
    assert results["parameters"]["subscriber_tiers"] == [5]
    assert len(results["tiers"]) == 1
    tier = results["tiers"][0]
    assert tier["subscribers"] == 5

    cursor = tier["groups"]["cursor"]
    assert cursor["subscribers"] == 5
    assert cursor["all_complete"] is True
    assert cursor["subscribers_complete"] == 5
    assert cursor["lost"] == {"sum": 0, "max": 0}
    assert cursor["duplicates"] == {"sum": 0, "max": 0}
    assert cursor["out_of_order"] == {"sum": 0, "max": 0}
    assert cursor["error_count"] == 0
    assert cursor["errors"] == []

    assert len(cursor["per_subscriber"]) == 5
    for subscriber in cursor["per_subscriber"]:
        assert subscriber["lost"] == 0
        assert subscriber["duplicates"] == 0
        assert subscriber["out_of_order"] == 0
        assert subscriber["complete"] is True
        assert subscriber["errors"] == []

    assert results["aggregates"]["cursor"]["lost"] == {"sum": 0, "max": 0}
    assert results["aggregates"]["cursor"]["duplicates"] == {"sum": 0, "max": 0}
    assert results["aggregates"]["cursor"]["out_of_order"] == {
        "sum": 0,
        "max": 0,
    }
    assert results["aggregates"]["cursor"]["error_count"] == 0
