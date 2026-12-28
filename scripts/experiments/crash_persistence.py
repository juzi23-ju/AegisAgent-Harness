#!/usr/bin/env python3
"""任务#78拆分单2/2：S1/S2 崩溃窗口 + S3 损坏状态（含生产 store 0 字节路径）。

S3 只用标准库；S1/S2 使用 aegis_agent.persistent。用法：
    python scripts/experiments/crash_persistence.py [--rounds 10]
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager, suppress
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import uuid

SCHEMA = "CREATE TABLE records (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
INSERT_SQL = "INSERT INTO records (id, payload) VALUES (?, ?)"
ROWS = 10
CORRUPTIONS = ("truncate_zero", "truncate_one_third", "garbage_head_100")
GARBAGE = (b"\xde\xad\xbe\xef\x00\xff\x13\x37" * 13)[:100]
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "experiments"
    / "crash-persistence-results.json"
)
LIMITATIONS = [
    "单机本地文件系统实验：不覆盖多节点、分布式复制或共享存储一致性。",
    "Fake/用户态仿真：损坏由普通文件截断与字节覆盖制造，崩溃由 os._exit(42) 制造，非真实硬件故障。",
    "非掉电语义：未模拟写缓存丢失、fsync 撕裂、电源故障时序与块设备/扇区级错误。",
    "样本量有限且 SQLite 行为依赖版本/页大小；WAL 恢复依赖 SQLite 自身恢复逻辑。",
]

# 可扩展骨架：后续场景（S1/S2 等）实现 run_xxx(rounds) -> dict（含 counts/limitations）后在此注册。
EXPERIMENTS = {}

LEASE_SECONDS = 0.05
LEASE_WAIT = 0.07
S1_SCOPE = "s1"
S2_SCOPE = "s2"


@contextmanager
def _temp_dir(prefix: str):
    path = Path(tempfile.gettempdir()) / f"{prefix}{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _persistent_api():
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from aegis_agent.persistent.store import ControlStore
    from aegis_agent.persistent.idempotency import ControlStoreIdempotencyStore
    from aegis_agent.persistent.ledger import MinimalLedger
    return ControlStore, ControlStoreIdempotencyStore, MinimalLedger


def _open_store(root: Path):
    """用生产 ControlStore 打开 root（Windows 下屏蔽 POSIX 0700 stat 校验）。"""
    ControlStore, _, _ = _persistent_api()
    if os.name != "nt":
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(root, 0o700)
        return ControlStore(root)
    root.mkdir(parents=True, exist_ok=True)
    original, target = Path.stat, str(root.resolve()).lower()

    def patched(self, *args, **kwargs):
        st = original(self, *args, **kwargs)
        if os.path.abspath(str(self)).lower() != target:
            return st
        return os.stat_result((st.st_mode & ~0o077, st.st_ino, st.st_dev, st.st_nlink, st.st_uid,
                               st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime))
    Path.stat = patched
    try:
        return ControlStore(root)
    finally:
        Path.stat = original


def _store_parts(root: Path, scope: str):
    _, IdemStore, MinimalLedger = _persistent_api()
    store = _open_store(root)
    return store, IdemStore(store, scope=scope, lease_seconds=LEASE_SECONDS), MinimalLedger(store, scope=scope)


def _append_log(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _log_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_child(*args) -> subprocess.CompletedProcess:
    script = str(Path(__file__).resolve())
    return subprocess.run(
        [sys.executable, script, *map(str, args)],
        capture_output=True, text=True, timeout=120,
    )


def _claim_and_crash(root, scope, fingerprint, log_path, key, effects) -> None:
    _, idem, ledger = _store_parts(Path(root), scope)
    outcome = asyncio.run(idem.get_or_reserve(key, fingerprint=fingerprint))
    if not outcome.owner:
        raise SystemExit("expected fresh idempotency key")
    ledger.reserve(key)
    for suffix in effects:
        _append_log(Path(log_path), f"{key}:{suffix}")
    os._exit(42)


def _submit(idem, ledger, key, fingerprint, log_path, effects):
    executed, unknown, error = [], False, None
    try:
        outcome = asyncio.run(idem.get_or_reserve(key, fingerprint=fingerprint))
    except Exception as exc:
        error, outcome = type(exc).__name__, None
        unknown = idem.peek(key)[0] == "unknown"
    if outcome is not None:
        unknown = bool(getattr(outcome, "unknown", False))
        if outcome.owner:
            with suppress(Exception):
                ledger.reserve(key)
            for suffix in effects:
                _append_log(Path(log_path), f"{key}:{suffix}")
                executed.append(suffix)
            asyncio.run(idem.complete(key, {"ok": True}))
            with suppress(Exception):
                ledger.settle(key)
    return {"unknown": unknown, "executed": executed, "error": error}


def _reconcile_pair(idem, ledger, key, status, ledger_status, result=None, error=None):
    if idem.peek(key)[0] == "unknown":
        if status == "completed":
            asyncio.run(idem.reconcile(key, status="completed", result=result))
        else:
            asyncio.run(idem.reconcile(key, status="failed", error=error))
    rec = ledger.get(key)
    if rec and rec["status"] == "reserved":
        ledger.freeze(key, reason="crash recovery")
        rec = ledger.get(key)
    if rec and rec["status"] == "frozen":
        ledger.reconcile(key, ledger_status, reason="crash recovery")


def _s1_group(records):
    counts = {"rounds": len(records),
              "duplicate_side_effects": sum(r["duplicate_side_effects"] for r in records),
              "duplicate_rounds": sum(1 for r in records if r["duplicate_side_effects"] > 0),
              "entered_unknown": sum(1 for r in records if r["entered_unknown"]),
              "unknown_auto_retry": sum(1 for r in records if r["unknown_auto_retry"]),
              "consistent_after_reconcile": sum(1 for r in records if r["consistent_after_reconcile"])}
    return {**counts, "counts": counts, "records": records}


def _s1_ablation_execute(log_path, state_path, key, crashed):
    _append_log(log_path, f"{key}:side_effect")
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state.update({"key": key, "executions": int(state.get("executions", 0)) + 1, "crashed": crashed})
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def _child_s1(root, log_path, key) -> None:
    _claim_and_crash(root, S1_SCOPE, "s1", log_path, key, ("side_effect",))


def _child_s1_inject(root, log_path, key) -> None:
    _, idem, ledger = _store_parts(Path(root), S1_SCOPE)
    if not asyncio.run(idem.get_or_reserve(key, fingerprint="s1")).owner:
        raise SystemExit("expected fresh idempotency key")
    ledger.reserve(key)
    _append_log(Path(log_path), f"{key}:side_effect")

    async def failing_complete(*args, **kwargs):
        raise OSError("injected accounting write failure")

    idem.complete = failing_complete
    try:
        asyncio.run(idem.complete(key, {"ok": True}))
    except OSError as exc:
        asyncio.run(idem.mark_unknown(key, f"complete failed: {exc}"))
        ledger.freeze(key, reason=f"complete failed: {exc}")


def _child_s1_ablation(log_path, state_path, key) -> None:
    _s1_ablation_execute(Path(log_path), Path(state_path), key, crashed=True)
    os._exit(42)


def _child_s2(root, log_path, key) -> None:
    _claim_and_crash(root, S2_SCOPE, "s2", log_path, key, ("phase1",))


def _child_s2_ablation(log_path, key) -> None:
    _append_log(Path(log_path), f"{key}:phase1")
    os._exit(42)


def _s1_recover(round_no, root, log_path, key, wait_lease):
    _, idem, ledger = _store_parts(Path(root), S1_SCOPE)
    if wait_lease:
        time.sleep(LEASE_WAIT)
    res = _submit(idem, ledger, key, "s1", log_path, ("side_effect",))
    lines = len(_log_lines(log_path))
    _reconcile_pair(idem, ledger, key, "completed", "settled",
                    result={"ok": True, "reconciled": True})
    final_status = idem.peek(key)[0]
    ledger_status = (ledger.get(key) or {}).get("status")
    consistent = (final_status == "completed" and ledger_status == "settled"
                  and lines == 1 and not idem.unknown_keys())
    return {"round": round_no, "log_lines": lines, "duplicate_side_effects": lines - 1,
            "entered_unknown": bool(res["unknown"] or final_status == "unknown"),
            "unknown_auto_retry": "side_effect" in res["executed"],
            "consistent_after_reconcile": bool(consistent),
            "final_status": final_status}


def _s1_round(round_no, tmp, mode):
    root, log_path = tmp / "store", tmp / "side_effect.log"
    key = f"{mode}-{round_no}"
    flag = "--child-s1" if mode == "mechanism" else "--child-s1-inject"
    proc = _run_child(flag, root, log_path, key)
    rec = _s1_recover(round_no, root, log_path, key, wait_lease=(mode == "mechanism"))
    rec["child_returncode"] = proc.returncode
    return rec


def _s1_ablation_round(round_no, tmp):
    log_path, state_path, key = tmp / "side_effect.log", tmp / "state.json", f"s1-abl-{round_no}"
    proc = _run_child("--child-s1-ablation", log_path, state_path, key)
    _s1_ablation_execute(log_path, state_path, key, False)
    after_retry = json.loads(state_path.read_text(encoding="utf-8"))
    lines = len(_log_lines(log_path))
    return {"round": round_no, "child_returncode": proc.returncode, "log_lines": lines,
            "duplicate_side_effects": lines - 1, "state_after_retry": after_retry}


def run_s1(rounds: int = 10) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    mech, inject, ablation = [], [], []
    for i in range(rounds):
        with _temp_dir("exp_s1_m_") as tmp:
            mech.append(_s1_round(i + 1, tmp, "mechanism"))
        with _temp_dir("exp_s1_b_") as tmp:
            inject.append(_s1_round(i + 1, tmp, "injection_b"))
        with _temp_dir("exp_s1_a_") as tmp:
            ablation.append(_s1_ablation_round(i + 1, tmp))
    abl_counts = {"rounds": len(ablation),
                  "duplicate_side_effects": sum(r["duplicate_side_effects"] for r in ablation),
                  "duplicate_rounds": sum(1 for r in ablation if r["duplicate_side_effects"] > 0)}
    return {"experiment": "S1_accounting_failure_window", "rounds": rounds,
            "mechanism": _s1_group(mech), "injection_b": _s1_group(inject),
            "ablation": {**abl_counts, "counts": abl_counts, "records": ablation},
            "limitations": LIMITATIONS}


def _s2_group(records):
    counts = {"rounds": len(records),
              "duplicate": sum(r["duplicate"] for r in records),
              "duplicate_rounds": sum(1 for r in records if r["duplicate"] > 0),
              "lost": sum(1 for r in records if r["lost"]),
              "final_consistent": sum(1 for r in records if r["final_consistent"])}
    return {**counts, "counts": counts, "records": records}


def _line_count(log_path, suffix):
    return sum(1 for line in _log_lines(log_path) if line.endswith(suffix))


def _s2_round(round_no, tmp):
    root, log_path, key = tmp / "store", tmp / "steps.log", f"s2-{round_no}"
    proc = _run_child("--child-s2", root, log_path, key)
    p1_crash = _line_count(log_path, f"{key}:phase1")
    _, idem, ledger = _store_parts(root, S2_SCOPE)
    status_before = idem.peek(key)[0]
    time.sleep(LEASE_WAIT)
    res = _submit(idem, ledger, key, "s2", log_path, ("phase1", "phase2"))
    p1, p2 = _line_count(log_path, f"{key}:phase1"), _line_count(log_path, f"{key}:phase2")
    duplicate = max(0, p1 - 1)
    system_has_record = status_before != "missing" or ledger.get(key) is not None
    unknown_recorded = res["unknown"] or idem.peek(key)[0] == "unknown"
    lost = bool(p1_crash > 0 and not system_has_record and not unknown_recorded)
    _reconcile_pair(idem, ledger, key, "failed", "released",
                    error=RuntimeError("crash between phase1 and phase2"))
    final_status = idem.peek(key)[0]
    ledger_status = (ledger.get(key) or {}).get("status")
    final_consistent = (duplicate == 0 and not lost and p1 == 1 and p2 == 0
                        and final_status == "failed" and ledger_status == "released"
                        and not idem.unknown_keys())
    return {"round": round_no, "child_returncode": proc.returncode, "phase1_after_crash": p1_crash,
            "phase1_lines": p1, "phase2_lines": p2, "duplicate": duplicate, "lost": lost,
            "final_status": final_status, "final_consistent": bool(final_consistent)}


def _s2_ablation_round(round_no, tmp):
    log_path, key = tmp / "steps.log", f"s2-abl-{round_no}"
    proc = _run_child("--child-s2-ablation", log_path, key)
    p1_crash = _line_count(log_path, f"{key}:phase1")
    _append_log(log_path, f"{key}:phase1")
    _append_log(log_path, f"{key}:phase2")
    p1, p2 = _line_count(log_path, f"{key}:phase1"), _line_count(log_path, f"{key}:phase2")
    duplicate = max(0, p1 - 1)
    lost = bool(p1_crash > 0)  # 消融组无 store 记录、无 unknown
    return {"round": round_no, "child_returncode": proc.returncode,
            "phase1_after_crash": p1_crash, "phase1_lines": p1, "phase2_lines": p2,
            "duplicate": duplicate, "lost": lost,
            "final_consistent": bool(duplicate == 0 and not lost and p1 == 1 and p2 == 1)}


def run_s2(rounds: int = 10) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    mech, ablation = [], []
    for i in range(rounds):
        with _temp_dir("exp_s2_m_") as tmp:
            mech.append(_s2_round(i + 1, tmp))
        with _temp_dir("exp_s2_a_") as tmp:
            ablation.append(_s2_ablation_round(i + 1, tmp))
    return {"experiment": "S2_intra_step_crash", "rounds": rounds,
            "mechanism": _s2_group(mech), "ablation": _s2_group(ablation),
            "definitions": {"duplicate": "phase1 日志行数-1（重复执行 phase1 的次数）",
                            "lost": "phase1 已发生但系统无记录且无 unknown",
                            "final_consistent": "duplicate==0 且 lost==0 且 phase1=1、phase2=0、"
                                                "idem=failed、ledger=released、无 unknown"},
            "limitations": LIMITATIONS}


def run_s3_production_zero_byte(rounds: int = 1) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    records = []
    for i in range(rounds):
        with _temp_dir("exp_s3_prod_") as tmp:
            root, rec = tmp / "state", {"round": i + 1}
            try:
                store = _open_store(root)
                with store.transaction() as db:
                    store.put("experiment_record", {"id": f"rec-{i}", "payload": "value"}, db)
                rec["records_before"] = len(store.list("experiment_record"))
                rec["db_size_before"] = store.path.stat().st_size
                db_path = store.path
            except Exception as exc:
                rec["setup_error"] = type(exc).__name__
                records.append(rec)
                continue
            with open(db_path, "wb"):
                pass
            rec["db_size_after_truncate"] = db_path.stat().st_size
            try:
                reopened = _open_store(root)
                rec["opened_ok"] = True
                rec["error_type"] = None
                rec["records_after"] = len(reopened.list("experiment_record"))
                with reopened.read_transaction() as db:
                    rec["user_version_after"] = db.execute("PRAGMA user_version").fetchone()[0]
                rec["db_size_after_reopen"] = db_path.stat().st_size
            except Exception as exc:
                rec["opened_ok"], rec["error_type"], rec["records_after"] = False, type(exc).__name__, None
            rec["silent_rebuild_empty"] = bool(rec.get("opened_ok") and rec.get("error_type") is None
                                              and rec.get("records_after") == 0)
            records.append(rec)
    silent = sum(1 for r in records if r.get("silent_rebuild_empty"))
    errors = sum(1 for r in records if r.get("error_type") or r.get("setup_error"))
    opened = sum(1 for r in records if r.get("opened_ok"))
    zero = sum(1 for r in records if r.get("records_after") == 0)
    verdict = "silent_rebuild_empty" if silent == rounds else ("error" if errors == rounds else "mixed")
    return {"scenario": "production_store_truncate_zero_byte_then_reopen", "rounds": rounds,
            "opened_ok": opened == rounds and errors == 0, "opened_ok_rounds": opened,
            "error_rounds": errors, "records_zero_rounds": zero,
            "silent_rebuild_empty_rounds": silent,
            "silent_rebuild_empty": silent == rounds and errors == 0,
            "records_after": 0 if zero == rounds else None, "verdict": verdict, "records": records}


def _rows() -> list[tuple[int, str]]:
    return [(i, f"record-{i}") for i in range(ROWS)]


def _build_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(SCHEMA)
        conn.executemany(INSERT_SQL, _rows())
        conn.commit()
    finally:
        conn.close()


def _build_json(json_path: Path) -> None:
    payload = {
        "records": [{"id": i, "payload": f"record-{i}"} for i in range(ROWS)]
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _apply_corruption(path: Path, corruption: str) -> None:
    size = path.stat().st_size
    if corruption == "truncate_zero":
        with open(path, "wb"):
            pass
    elif corruption == "truncate_one_third":
        with open(path, "r+b") as fh:
            fh.truncate(size // 3)
    elif corruption == "garbage_head_100":
        garbage = GARBAGE[: min(100, size)]
        if garbage:
            with open(path, "r+b") as fh:
                fh.write(garbage)
    else:
        raise ValueError(f"unknown corruption: {corruption}")


def _probe_sqlite(db_path: Path) -> dict:
    opened_ok = False
    error_type = None
    rows_seen = None
    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        opened_ok = True
    except sqlite3.Error as exc:
        error_type = type(exc).__name__
    if conn is not None:
        try:
            row = conn.execute("SELECT count(*) FROM records").fetchone()
            rows_seen = int(row[0])
        except sqlite3.Error as exc:
            error_type = type(exc).__name__
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    silent_empty = bool(opened_ok and error_type is None and rows_seen == 0)
    return {
        "opened_ok": opened_ok,
        "error_type": error_type,
        "rows_seen": rows_seen,
        "silent_empty": silent_empty,
    }


def _probe_json(json_path: Path) -> dict:
    opened_ok = False
    error_type = None
    rows_seen = None
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            opened_ok = True
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            rows_seen = len(data["records"])
        elif isinstance(data, list):
            rows_seen = len(data)
        else:
            rows_seen = 0
    except (OSError, ValueError) as exc:
        error_type = type(exc).__name__
    silent_empty = bool(opened_ok and error_type is None and rows_seen == 0)
    return {
        "opened_ok": opened_ok,
        "error_type": error_type,
        "rows_seen": rows_seen,
        "silent_empty": silent_empty,
    }


def _aggregate(records: list[dict]) -> dict:
    error_types: dict[str, int] = {}
    rows_dist: dict[str, int] = {}
    for rec in records:
        et = rec.get("error_type")
        if et:
            error_types[et] = error_types.get(et, 0) + 1
        rs = rec.get("rows_seen")
        key = "none" if rs is None else str(rs)
        rows_dist[key] = rows_dist.get(key, 0) + 1
    return {
        "rounds": len(records),
        "opened_ok": sum(1 for r in records if r["opened_ok"]),
        "errors": sum(1 for r in records if r["error_type"]),
        "error_types": error_types,
        "rows_seen_distribution": rows_dist,
        "silent_empty": sum(1 for r in records if r["silent_empty"]),
        "records": records,
    }


def _wal_child(db_path: str) -> None:
    """子进程：WAL 模式写入 10 条且不 checkpoint，随后 os._exit(42)。"""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute(SCHEMA)
    conn.executemany(INSERT_SQL, _rows())
    conn.commit()
    # 故意不 conn.close()、不 checkpoint，模拟进程崩溃。
    os._exit(42)


def run_wal_scenario() -> dict:
    with _temp_dir("exp_s3_wal_") as tmp:
        db_path = Path(tmp) / "wal.db"
        script = str(Path(__file__).resolve())
        proc = subprocess.run(
            [sys.executable, script, "--child-wal", str(db_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        wal_path = Path(str(db_path) + "-wal")
        shm_path = Path(str(db_path) + "-shm")
        wal_present = wal_path.exists()
        shm_present = shm_path.exists()
        probe = _probe_sqlite(db_path)
        return {
            "scenario": "wal_insert_10_no_checkpoint_child_os_exit_42",
            "expected_rows": ROWS,
            "child_returncode": proc.returncode,
            "child_stdout": proc.stdout.strip(),
            "child_stderr": proc.stderr.strip(),
            "wal_file_present_before_reopen": wal_present,
            "shm_file_present_before_reopen": shm_present,
            "opened_ok": probe["opened_ok"],
            "error_type": probe["error_type"],
            "rows_after_reopen": probe["rows_seen"],
            "silent_empty": probe["silent_empty"],
            "recovered": probe["rows_seen"] == ROWS,
        }


def run_s3(rounds: int = 10) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    sqlite_records: dict[str, list[dict]] = {c: [] for c in CORRUPTIONS}
    json_records: dict[str, list[dict]] = {c: [] for c in CORRUPTIONS}
    for _ in range(rounds):
        with _temp_dir("exp_s3_") as tmp_dir:
            for corruption in CORRUPTIONS:
                db_path = tmp_dir / f"sqlite_{corruption}.db"
                _build_sqlite(db_path)
                _apply_corruption(db_path, corruption)
                rec = _probe_sqlite(db_path)
                rec["round"] = len(sqlite_records[corruption]) + 1
                rec["corruption"] = corruption
                sqlite_records[corruption].append(rec)

                json_path = tmp_dir / f"json_{corruption}.json"
                _build_json(json_path)
                _apply_corruption(json_path, corruption)
                jrec = _probe_json(json_path)
                jrec["round"] = len(json_records[corruption]) + 1
                jrec["corruption"] = corruption
                json_records[corruption].append(jrec)

    sqlite_stats = {c: _aggregate(sqlite_records[c]) for c in CORRUPTIONS}
    json_stats = {c: _aggregate(json_records[c]) for c in CORRUPTIONS}
    wal = run_wal_scenario()
    production = run_s3_production_zero_byte(rounds)

    sqlite_silent = sum(s["silent_empty"] for s in sqlite_stats.values())
    json_silent = sum(s["silent_empty"] for s in json_stats.values())
    counts = {
        "sqlite": {
            "total_rounds": rounds * len(CORRUPTIONS),
            "opened_ok": sum(s["opened_ok"] for s in sqlite_stats.values()),
            "errors": sum(s["errors"] for s in sqlite_stats.values()),
            "silent_empty": sqlite_silent,
            "silent_empty_by_corruption": {
                c: sqlite_stats[c]["silent_empty"] for c in CORRUPTIONS
            },
            "rows_seen_distribution_by_corruption": {
                c: sqlite_stats[c]["rows_seen_distribution"] for c in CORRUPTIONS
            },
        },
        "json": {
            "total_rounds": rounds * len(CORRUPTIONS),
            "opened_ok": sum(s["opened_ok"] for s in json_stats.values()),
            "errors": sum(s["errors"] for s in json_stats.values()),
            "silent_empty": json_silent,
            "silent_empty_by_corruption": {
                c: json_stats[c]["silent_empty"] for c in CORRUPTIONS
            },
            "rows_seen_distribution_by_corruption": {
                c: json_stats[c]["rows_seen_distribution"] for c in CORRUPTIONS
            },
        },
        "silent_loss_comparison": {
            "definition": "opened_ok 且无 error 且 rows_seen == 0 记为 silent_empty",
            "sqlite_silent_empty": sqlite_silent,
            "json_silent_empty": json_silent,
            "note": "SQLite 损坏后倾向抛错（fail-loud）；JSON 解析失败同样抛错。"
            "0 字节 SQLite 可被打开但查询 records 报表不存在，按定义不计为静默空库。",
        },
        "wal": {
            "expected_rows": ROWS,
            "rows_after_reopen": wal["rows_after_reopen"],
            "recovered": wal["recovered"],
            "child_returncode": wal["child_returncode"],
            "wal_file_present_before_reopen": wal[
                "wal_file_present_before_reopen"
            ],
        },
    }
    return {
        "experiment": "S3_crash_persistence_corruption",
        "generated_by": "scripts/experiments/crash_persistence.py",
        "rounds": rounds,
        "records_per_db": ROWS,
        "corruptions": list(CORRUPTIONS),
        "sqlite": sqlite_stats,
        "json": json_stats,
        "wal": wal,
        "production_zero_byte": production,
        "counts": counts,
        "limitations": LIMITATIONS,
    }


EXPERIMENTS["s3"] = run_s3
EXPERIMENTS["s1"] = run_s1
EXPERIMENTS["s2"] = run_s2


def run_all(rounds: int = 10) -> dict:
    s1, s2, s3 = run_s1(rounds), run_s2(rounds), run_s3(rounds)
    return {"experiment": "task78_crash_persistence_s1_s2_s3",
            "generated_by": "scripts/experiments/crash_persistence.py", "rounds": rounds,
            "s1": s1, "s2": s2, "s3": s3,
            "production_zero_byte": s3["production_zero_byte"], "limitations": LIMITATIONS}


EXPERIMENTS["all"] = run_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S1/S2/S3 crash-persistence experiments")
    parser.add_argument("--child-wal", metavar="DBPATH",
                        help="内部模式：WAL 插入 10 条不 checkpoint 后 os._exit(42)")
    child_specs = {
        "--child-s1": (3, _child_s1, "S1 记账失败窗口（complete 前崩溃）"),
        "--child-s1-inject": (3, _child_s1_inject, "S1 注入 complete 失败后 mark_unknown"),
        "--child-s1-ablation": (3, _child_s1_ablation, "S1 消融组（无幂等副作用后崩溃）"),
        "--child-s2": (3, _child_s2, "S2 步内崩溃（写 phase1 后崩溃）"),
        "--child-s2-ablation": (2, _child_s2_ablation, "S2 消融组（写 phase1 后崩溃，无幂等）"),
    }
    for flag, (arity, _, help_text) in child_specs.items():
        parser.add_argument(flag, nargs=arity, dest=flag[2:].replace("-", "_"),
                            metavar="ARG", help=help_text)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="all")
    parser.add_argument("--rounds", type=int, default=10, help="每组重复轮数")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="结果 JSON 输出路径")
    args = parser.parse_args(argv)
    if args.child_wal:
        _wal_child(args.child_wal)
        return 42
    for flag, (_, handler, _) in child_specs.items():
        values = getattr(args, flag[2:].replace("-", "_"))
        if values:
            handler(*values)
            return 0
    result = EXPERIMENTS[args.experiment](rounds=args.rounds)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())