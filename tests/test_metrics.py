"""Small-scale metrics checks (full run: scripts/run_metrics.py)."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_metrics", ROOT / "scripts" / "run_metrics.py")
metrics = importlib.util.module_from_spec(spec)
sys.modules["run_metrics"] = metrics
spec.loader.exec_module(metrics)


def test_fault_injection_honest_rate():
    fake = metrics.FakeModel().start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = metrics.fault_injection(fake, Path(tmp))
    finally:
        fake.stop()
    assert result["total"] == 6
    by_name = {item["name"]: item["passed"] for item in result["scenarios"]}
    assert by_name["上游500后重试成功"] is True
    assert by_name["重复提交幂等单run"] is True
    assert by_name["审批拒绝无副作用"] is True
    assert by_name["预算上限明确拦截"] is True
    assert by_name["MCP不可达错误可读"] is True
    assert result["passed"] == 6


def test_concurrency_consistency_small():
    fake = metrics.FakeModel().start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = metrics.concurrency(fake, Path(tmp), tasks=6, duplicates=3)
    finally:
        fake.stop()
    assert result["all_terminal"] is True
    assert result["consistent"] is True
    assert result["unique_runs"] == 7
    assert result["p95_ms"] >= result["p50_ms"] > 0


def test_evaluation_success_rate():
    fake = metrics.FakeModel().start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = metrics.evaluation(fake, Path(tmp))
    finally:
        fake.stop()
    assert result == {"passed": 12, "total": 12, "rate": 1.0}


def test_experiment_summaries_from_existing_json():
    exp = metrics.load_experiment_summaries()
    conc = exp["concurrent_duplicate"]
    assert conc["idempotency_on"]["unique_runs"] == 20
    assert conc["idempotency_on"]["duplicate_side_effects"] == 0
    assert conc["ablation_baseline"]["unique_runs"] == 500
    assert conc["ablation_baseline"]["duplicate_side_effects"] == 480
    sse = exp["sse_recovery"]
    assert sse["cursor_resume"] == {"rounds": 9, "lost": 0, "duplicates": 0,
                                    "out_of_order": 0, "gap_events_recovered": 90}
    assert sse["no_cursor_replay"]["duplicates"] == 243
    rec = exp["task_recovery"]
    assert rec["persisted_resume"]["total_repeated_steps"] == 0
    assert rec["ablation_rerun_all"]["total_repeated_steps"] == 75
    collab = exp["multi_model_collaboration"]
    assert collab["completed_samples"] == 64
    assert collab["review_findings_total"] == 56
    assert collab["observational_only"] is True

    grad = exp["concurrency_gradient"]
    assert grad["available"] is True
    assert [g["concurrency"] for g in grad["gradient"]] == [20, 50, 100, 200, 500]
    assert all(g["errors"] == 0 and g["error_rate"] == 0.0 for g in grad["gradient"])
    assert all(g["unique_runs"] == g["submissions"] for g in grad["gradient"])
    assert grad["gradient"][-1]["submissions"] == 500
    same = grad["same_key_comparison"]["same_key"]
    assert same["unique_runs"] == 1
    assert same["duplicate_side_effects"] == 0
    assert grad["same_key_comparison"]["different_key"]["unique_runs"] == 100

    multi = exp["multi_instance"]
    assert multi["available"] is True
    assert multi["same_key"]["unique_runs"] == 1
    assert multi["different_keys"]["unique_runs"] == 100
    assert multi["mixed"]["unique_runs"] == 51
    assert all(multi[k]["duplicate_side_effects"] == 0
               for k in ("same_key", "different_keys", "mixed"))
    assert multi["state_consistency"]["consistent"] is True
    assert multi["state_consistency"]["mismatch_count"] == 0
    assert multi["cold_start_race"]["rounds"] == 10
    assert multi["cold_start_race"]["success_rounds"] == 9
    assert multi["cold_start_race"]["failure_rounds"] == 1
    assert multi["cold_start_race"]["database_locked_failure_rounds"] == 1

    sse_conc = exp["sse_concurrent_recovery"]
    assert sse_conc["available"] is True
    cursor = sse_conc["cursor_resume"]
    assert cursor["subscribers_total"] == 35
    assert cursor["subscribers_complete"] == 35
    assert cursor["lost"] == 0
    assert cursor["duplicates"] == 0
    assert cursor["out_of_order"] == 0
    control = sse_conc["no_cursor_replay"]
    assert control["lost"] == 0
    assert control["duplicates"] == 945
    assert control["out_of_order"] == 35


def test_experiment_summaries_missing_files(tmp_path):
    exp = metrics.load_experiment_summaries(tmp_path)
    assert all(v == {"available": False} for v in exp.values())


def test_expanded_runtime_summaries_keep_scope_and_negative_results(tmp_path):
    import json
    root = tmp_path / 'docs' / 'experiments' / 'runtime-matrix'
    dag = root / 'dag'
    dag.mkdir(parents=True)
    (dag / 'results.json').write_text(json.dumps({'runs': 4, 'all_verified': True,
        'raw_source': 'raw.jsonl.gz', 'metadata': {'config': {'repeats': 2}, 'generated_at_unix': 1},
        'summaries': [{'shape': 'chain', 'distribution': 'uniform', 'concurrency': 2, 'pairs': 2,
                      'median_paired_reduction_pct': -5, 'batch': {'median': 1}, 'dynamic': {'median': 1.05}}]}))
    sse = root / 'sse'
    sse.mkdir()
    (sse / 'results.json').write_text(json.dumps({'runs': 2, 'all_complete': True,
        'raw_source': 'raw.jsonl.gz', 'metadata': {'config': {'transport': 'real loopback TCP'}},
        'summaries': [{'scenario': 'idle', 'clients': 8, 'mode': 'notify_raw', 'runs': 1,
                       'event_queries_per_second': {'median': 8}, 'all_complete': True}]}))
    result = metrics.load_experiment_summaries(tmp_path)
    assert result['dag_matrix']['conditions'][0]['median_paired_reduction_pct'] == -5
    assert result['dag_matrix']['runs'] == 4
    assert result['http_sse_matrix']['parameters']['transport'] == 'real loopback TCP'
    assert result['http_sse_matrix']['all_complete'] is True


def test_merging_experiments_does_not_redate_historical_base_metrics(tmp_path, monkeypatch):
    import json
    path = tmp_path / 'report.json'
    path.write_text(json.dumps({'generated_at': '2026-12-23T00:00:00Z', 'fault_injection': {'passed': 6}}))
    monkeypatch.setattr(sys, 'argv', ['run_metrics.py', '--merge-experiments', str(path)])
    assert metrics.main() == 0
    result = json.loads(path.read_text())
    assert result['generated_at'] == '2026-12-23T00:00:00Z'
    assert result['fault_injection'] == {'passed': 6}
    assert result['experiment_summaries_updated_at']
