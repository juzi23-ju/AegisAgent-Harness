"""Tests for the #66 SSE disconnect/resume ablation experiment script."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "sse_recovery.py"


def _load_experiment_module():
    spec = importlib.util.spec_from_file_location("exp66_sse_recovery", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sse_recovery_small_ablation():
    module = _load_experiment_module()
    results = module.run_experiment(
        ticks=12,
        breakpoints=[5],
        rounds=1,
        disconnect_ticks=3,
    )

    records = results["records"]
    group_a = [record for record in records if record["group"] == "A"]
    group_b = [record for record in records if record["group"] == "B"]
    assert len(group_a) == 1
    assert len(group_b) == 1
    a = group_a[0]
    b = group_b[0]

    assert a["gap_events_produced"] == 3
    assert a["gap_events_recovered"] == 3
    assert a["lost"] == 0
    assert a["duplicates"] == a["received_before_disconnect"]
    assert a["complete"] is True

    assert b["gap_events_produced"] == 3
    assert b["gap_events_recovered"] == 3
    assert b["lost"] == 0
    assert b["duplicates"] == 0
    assert b["out_of_order"] == 0
    assert b["complete"] is True

    # Raw counts and aggregates stay consistent.
    assert results["aggregates"]["A"]["duplicates"]["sum"] == a["duplicates"]
    assert results["aggregates"]["B"]["lost"]["sum"] == 0
    assert results["aggregates"]["B"]["complete_all"] is True
    assert results["aggregates"]["A"]["rounds"] == 1


def test_sse_recovery_writes_json_to_temp_dir():
    module = _load_experiment_module()
    results = module.run_experiment(
        ticks=8,
        breakpoints=[3],
        rounds=1,
        disconnect_ticks=2,
    )
    tmp_dir = Path(tempfile.gettempdir()) / f"aegis-agent-exp66-test-{uuid.uuid4().hex}"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        output_path = tmp_dir / "nested" / "result.json"
        module.write_results(results, output_path)
        assert output_path.is_file()
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        assert loaded["parameters"]["tick_total"] == 8
        assert loaded["parameters"]["disconnect_ticks"] == 2
        assert len(loaded["records"]) == 2
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)