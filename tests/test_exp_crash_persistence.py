import importlib.util
from pathlib import Path

import pytest

from aegis_agent.persistent.store import ControlStore, StateConflict

_SPEC = importlib.util.spec_from_file_location(
    "exp_crash_persistence",
    Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "crash_persistence.py",
)
cp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cp)


def test_s1_mechanism_no_duplicate_no_auto_retry():
    result = cp.run_s1(rounds=2)
    mech = result["mechanism"]["counts"]
    assert mech["duplicate_side_effects"] == 0
    assert mech["unknown_auto_retry"] == 0
    assert mech["consistent_after_reconcile"] == 2
    assert result["ablation"]["counts"]["duplicate_side_effects"] == 2


def test_s2_mechanism_no_duplicate_no_lost():
    result = cp.run_s2(rounds=2)
    mech = result["mechanism"]["counts"]
    assert mech["duplicate"] == 0 and mech["lost"] == 0 and mech["final_consistent"] == 2
    assert result["ablation"]["counts"]["duplicate"] == 2


def test_s3_production_zero_byte_silent_rebuild():
    rounds = 1
    prod = cp.run_s3_production_zero_byte(rounds=rounds)
    assert prod["error_rounds"] == rounds and prod["silent_rebuild_empty_rounds"] == 0


def test_zero_byte_existing_store_raises_conflict(tmp_path):
    store = cp._open_store(tmp_path / "control")
    with store.transaction() as db:
        store.put("experiment_record", {"id": "r1", "agent": "r1"}, db)
    store.path.write_bytes(b"")
    with pytest.raises(StateConflict, match="empty or corrupt.*preserve database"):
        cp._open_store(store.root)
    assert cp._open_store(tmp_path / "fresh").get("experiment_record", "r1") is None
