"""Experiment #65 D3: DAG task-level recovery ablation comparison.

This experiment measures *DAG task-level persistence* recovery of the existing
``LightDAG`` scheduler backed by ``SqliteTaskGraphStore``.  It is NOT a general
Agent checkpoint mechanism: only persisted DAG task state is recovered.

Two groups share identical Fake work, side-effect recording, timing, crash
injection and persistence directory layout; only the recovery strategy differs:

* Group A (ablation baseline, no recovery): discard/clear persisted DAG progress
  and rerun all N steps from scratch (external side-effect log is retained).
* Group B (existing mechanism): resume the same persisted run in a new process
  and only execute tasks that are not already VERIFIED.

Run directly::

    python scripts/experiments/task_recovery.py

It writes ``docs/experiments/task-recovery-results.json`` and prints a summary.
Child-process modes (``--child crash|recover``) are internal implementation
details used to obtain true subprocess termination for the crash simulation and
a fresh process/new scheduler instance for recovery.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Fixed experiment parameters (overridable only through run_experiment() for
# the small-scale test; the CLI entry point always uses these constants).
# ---------------------------------------------------------------------------
N = 10
CRASH_POINTS = [3, 5, 7]
ROUNDS = 5
STEP_SLEEP_MS = 20
LEASE_SECONDS = 0.4
GROUPS = ("A", "B")
CRASH_EXIT_CODE = 42

WORKER_KEY = "step-worker"
VERIFIER_KEY = "step-verify"
TENANT_ID = "exp65-tenant"
PROJECT_ID = "exp65-project"
RUN_ID_PREFIX = "exp65"

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).resolve()
RESULTS_PATH = REPO_ROOT / "docs" / "experiments" / "task-recovery-results.json"

_DAG_MODULE: Any = None


# ---------------------------------------------------------------------------
# Runtime loading
# ---------------------------------------------------------------------------
def _install_stub_parent_package() -> None:
    """Load ``aegis_agent.dag`` without executing the heavy top-level package.

    Child processes only need the DAG runtime (and its security/capability
    dependencies).  Registering a lightweight package placeholder pointing at
    ``aegis_agent/`` avoids importing unrelated top-level dependencies (for
    example optional LLM SDKs) and keeps each child process start-up fast.
    Production code is not modified.
    """
    existing = sys.modules.get("aegis_agent")
    if existing is not None and getattr(existing, "_exp65_stub", False):
        return
    for name in list(sys.modules):
        if name == "aegis_agent" or name.startswith("aegis_agent."):
            del sys.modules[name]
    package = types.ModuleType("aegis_agent")
    package.__path__ = [str(REPO_ROOT / "aegis_agent")]  # type: ignore[attr-defined]
    package._exp65_stub = True  # type: ignore[attr-defined]
    sys.modules["aegis_agent"] = package


def _load_dag() -> Any:
    global _DAG_MODULE
    if _DAG_MODULE is not None:
        return _DAG_MODULE
    try:
        module = importlib.import_module("aegis_agent.dag")
    except ImportError:
        _install_stub_parent_package()
        module = importlib.import_module("aegis_agent.dag")
    _DAG_MODULE = module
    return module


def _security_context() -> Any:
    _load_dag()
    from aegis_agent.security import SecurityContext

    return SecurityContext(user_id="exp65-d3", tenant_id=TENANT_ID, project_id=PROJECT_ID)


# ---------------------------------------------------------------------------
# Fake workload
# ---------------------------------------------------------------------------
def _expected_value(step: int) -> int:
    return step * (step + 1) // 2


def _build_tasks(n: int) -> list[Any]:
    dag = _load_dag()
    tasks = []
    previous: str | None = None
    for step in range(1, n + 1):
        task_id = f"step-{step:02d}"
        tasks.append(
            dag.TaskSpec(
                task_id=task_id,
                goal=f"step {step} of {n}",
                acceptance_contract={"step": step, "value": _expected_value(step)},
                worker_key=WORKER_KEY,
                verifier_key=VERIFIER_KEY,
                depends_on=(previous,) if previous else (),
                metadata={"step": step},
            )
        )
        previous = task_id
    return tasks


def _build_config(lease_seconds: float) -> Any:
    dag = _load_dag()
    return dag.DAGConfig(
        scheduler_lease_seconds=lease_seconds,
        task_lease_seconds=lease_seconds,
    )


async def _verify_step(request: Any) -> bool:
    try:
        content = json.loads(request.candidate_content.decode("utf-8"))
    except Exception:
        return False
    step = int(request.task.spec.metadata["step"])
    return content == {"step": step, "value": _expected_value(step)}


def _build_runtime(config: dict[str, Any], *, crash_after_k: int | None) -> tuple[Any, Any, Any]:
    dag = _load_dag()

    class StepWorker:
        async def execute(self, context: Any) -> Any:
            step = int(context.task.spec.metadata["step"])
            if crash_after_k is not None and step == crash_after_k + 1:
                # Abrupt process termination at the entry of the first step
                # after the k completed steps (before its side effect).
                os._exit(CRASH_EXIT_CODE)
            with open(config["side_effects_path"], "a", encoding="utf-8") as stream:
                stream.write(f"{step}\n")
                stream.flush()
                os.fsync(stream.fileno())
            await asyncio.sleep(config["step_sleep_ms"] / 1000.0)
            return dag.TaskOutcome.candidate({"step": step, "value": _expected_value(step)})

    def make_worker(context: Any = None) -> Any:
        return StepWorker()

    worker_factory = dag.RegistryWorkerFactory()
    worker_factory.register_factory(WORKER_KEY, make_worker)
    verifier = dag.CallableVerifier(VERIFIER_KEY, _verify_step, version="1")
    store = dag.SqliteTaskGraphStore(config["db_path"])
    artifact_store = dag.LocalArtifactStore(
        config["artifacts_dir"],
        max_artifact_bytes=_build_config(config["lease_seconds"]).max_artifact_bytes,
    )
    scheduler = dag.LightDAG(
        store=store,
        artifact_store=artifact_store,
        worker_factory=worker_factory,
        verifiers={VERIFIER_KEY: verifier},
        config=_build_config(config["lease_seconds"]),
        scheduler_id=config["scheduler_id"],
    )
    return store, artifact_store, (scheduler, dag)


# ---------------------------------------------------------------------------
# Child process modes
# ---------------------------------------------------------------------------
def _child_crash(config: dict[str, Any]) -> None:
    _install_stub_parent_package()
    store, _artifact_store, (scheduler, dag) = _build_runtime(
        config, crash_after_k=int(config["crash_after_k"])
    )
    run = scheduler.create_run(
        _build_tasks(int(config["n"])),
        run_id=config["run_id"],
        context=_security_context(),
    )
    scheduler.run(run.run_id, context=_security_context())
    store.close()
    raise RuntimeError("simulated crash was not triggered")


def _child_recover(config: dict[str, Any]) -> None:
    _install_stub_parent_package()
    started = time.perf_counter()
    group = config["group"]
    run_id = config["run_id"]
    n = int(config["n"])
    if group == "A":
        # Ablation baseline: ignore/clear persisted DAG progress, keep the
        # external side-effect log, and rerun all N steps from scratch.
        for suffix in ("", "-wal", "-shm"):
            persisted = Path(f"{config['db_path']}{suffix}")
            if persisted.exists():
                persisted.unlink()
        artifact_root = Path(config["artifacts_dir"])
        if artifact_root.exists():
            shutil.rmtree(artifact_root, ignore_errors=True)
        store, _artifact_store, (scheduler, dag) = _build_runtime(
            config, crash_after_k=None
        )
        run = scheduler.create_run(
            _build_tasks(n),
            run_id=run_id,
            context=_security_context(),
        )
        result = scheduler.run(run.run_id, context=_security_context())
    elif group == "B":
        # Existing mechanism: reopen the same SQLite graph, wait for the stale
        # lease held by the terminated process's claimed attempt to expire, then
        # resume with a new process and new scheduler instance.
        store, _artifact_store, (scheduler, dag) = _build_runtime(
            config, crash_after_k=None
        )
        deadline = time.monotonic() + max(5.0, float(config["lease_seconds"]) * 10.0)
        while store.expire_attempts(run_id) == 0:
            if time.monotonic() > deadline:
                raise TimeoutError("stale attempt lease did not expire in time")
            time.sleep(0.005)
        result = asyncio.run(scheduler.resume(run_id, context=_security_context()))
    else:
        raise ValueError(f"unknown group: {group}")

    recovery_ms = (time.perf_counter() - started) * 1000.0
    payload = {
        "group": group,
        "final_status": result.status.value,
        "recovery_ms": recovery_ms,
    }
    Path(config["result_path"]).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    store.close()


# ---------------------------------------------------------------------------
# Parent process helpers
# ---------------------------------------------------------------------------
def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _run_child(mode: str, config_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), existing]))
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--child",
            mode,
            "--config",
            str(config_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )


def _read_side_effects(path: Path) -> list[int]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [int(line.strip()) for line in lines if line.strip()]


def _count_verified_tasks(db_path: str, run_id: str) -> int:
    dag = _load_dag()
    store = dag.SqliteTaskGraphStore(db_path)
    try:
        return sum(
            1
            for task in store.list_tasks(run_id)
            if task.state.status == dag.DAGTaskStatus.VERIFIED
        )
    finally:
        store.close()


def _validate_final_state(
    db_path: str,
    artifacts_dir: str,
    run_id: str,
    n: int,
) -> tuple[set[int], bool]:
    dag = _load_dag()
    store = dag.SqliteTaskGraphStore(db_path)
    try:
        verified_steps = {
            int(task.spec.metadata["step"])
            for task in store.list_tasks(run_id)
            if task.state.status == dag.DAGTaskStatus.VERIFIED
        }
        manifests = store.list_artifacts(run_id, f"step-{n:02d}")
        final_value_ok = False
        if manifests:
            artifact_store = dag.LocalArtifactStore(artifacts_dir)
            payload = artifact_store.read(manifests[0], _security_context())
            try:
                final_value_ok = json.loads(payload.decode("utf-8")) == {
                    "step": n,
                    "value": _expected_value(n),
                }
            except Exception:
                final_value_ok = False
        return verified_steps, final_value_ok
    finally:
        store.close()


def _run_round(
    *,
    group: str,
    crash_after_k: int,
    round_index: int,
    n: int,
    step_sleep_ms: int,
    lease_seconds: float,
    root_dir: Path,
) -> dict[str, Any]:
    round_dir = root_dir / f"{group}-k{crash_after_k}-r{round_index}"
    round_dir.mkdir(parents=True, exist_ok=True)
    db_path = round_dir / "dag.sqlite3"
    artifacts_dir = round_dir / "artifacts"
    side_effects_path = round_dir / "side_effects.log"
    recovery_result_path = round_dir / "recovery_result.json"
    run_id = f"{RUN_ID_PREFIX}-{group}-k{crash_after_k}-r{round_index}"

    base_config: dict[str, Any] = {
        "group": group,
        "db_path": str(db_path),
        "artifacts_dir": str(artifacts_dir),
        "side_effects_path": str(side_effects_path),
        "run_id": run_id,
        "n": n,
        "step_sleep_ms": step_sleep_ms,
        "lease_seconds": lease_seconds,
    }
    crash_config_path = round_dir / "crash_config.json"
    _write_json(
        crash_config_path,
        {
            **base_config,
            "crash_after_k": crash_after_k,
            "scheduler_id": f"crash-scheduler-{group}-{crash_after_k}-{round_index}",
        },
    )
    started = time.perf_counter()

    crash = _run_child("crash", crash_config_path)
    if crash.returncode != CRASH_EXIT_CODE:
        raise RuntimeError(
            f"crash child failed (returncode={crash.returncode})\n"
            f"stdout:\n{crash.stdout}\nstderr:\n{crash.stderr}"
        )

    completed_before_crash = _count_verified_tasks(str(db_path), run_id)
    pre_side_effects = _read_side_effects(side_effects_path)
    if completed_before_crash != crash_after_k or len(pre_side_effects) != crash_after_k:
        raise RuntimeError(
            "crash point mismatch: "
            f"verified={completed_before_crash}, side_effects={pre_side_effects}, "
            f"expected={crash_after_k}"
        )

    recover_config_path = round_dir / "recover_config.json"
    _write_json(
        recover_config_path,
        {
            **base_config,
            "crash_after_k": None,
            "scheduler_id": f"recovery-scheduler-{group}-{crash_after_k}-{round_index}",
            "result_path": str(recovery_result_path),
        },
    )
    recovered = _run_child("recover", recover_config_path)
    if recovered.returncode != 0:
        raise RuntimeError(
            f"recovery child failed (returncode={recovered.returncode})\n"
            f"stdout:\n{recovered.stdout}\nstderr:\n{recovered.stderr}"
        )
    recovery_info = json.loads(recovery_result_path.read_text(encoding="utf-8"))

    post_side_effects = _read_side_effects(side_effects_path)
    post_records = post_side_effects[len(pre_side_effects):]
    pre_steps = set(pre_side_effects)
    repeated_steps = sum(1 for step in post_records if step in pre_steps)
    duplicate_side_effects = len(post_side_effects) - len(set(post_side_effects))

    verified_steps, final_value_ok = _validate_final_state(
        str(db_path), str(artifacts_dir), run_id, n
    )
    final_status = str(recovery_info["final_status"])
    expected_steps = set(range(1, n + 1))
    result_correct = bool(
        final_status == "succeeded"
        and verified_steps == expected_steps
        and final_value_ok
        and expected_steps.issubset(set(post_side_effects))
    )

    total_ms = (time.perf_counter() - started) * 1000.0
    return {
        "group": group,
        "crash_after_k": crash_after_k,
        "total_steps": n,
        "completed_before_crash": completed_before_crash,
        "repeated_steps": repeated_steps,
        "duplicate_side_effects": duplicate_side_effects,
        "final_status": final_status,
        "result_correct": result_correct,
        "recovery_ms": round(float(recovery_info["recovery_ms"]), 3),
        "total_ms": round(total_ms, 3),
    }


# ---------------------------------------------------------------------------
# Aggregation / experiment entry point
# ---------------------------------------------------------------------------
def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _aggregate(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rounds": len(rounds),
        "total_repeated_steps": sum(int(item["repeated_steps"]) for item in rounds),
        "mean_repeated_steps": _mean([float(item["repeated_steps"]) for item in rounds]),
        "total_duplicate_side_effects": sum(
            int(item["duplicate_side_effects"]) for item in rounds
        ),
        "mean_duplicate_side_effects": _mean(
            [float(item["duplicate_side_effects"]) for item in rounds]
        ),
        "correct_rounds": sum(1 for item in rounds if item["result_correct"]),
        "correct_rate": round(
            sum(1 for item in rounds if item["result_correct"]) / len(rounds), 4
        )
        if rounds
        else 0.0,
        "mean_recovery_ms": _mean([float(item["recovery_ms"]) for item in rounds]),
        "sum_recovery_ms": round(sum(float(item["recovery_ms"]) for item in rounds), 3),
        "mean_total_ms": _mean([float(item["total_ms"]) for item in rounds]),
        "sum_total_ms": round(sum(float(item["total_ms"]) for item in rounds), 3),
    }


def summarize_rounds(
    rounds: list[dict[str, Any]],
    crash_points: list[int],
) -> dict[str, Any]:
    by_group_point: dict[str, dict[str, Any]] = {}
    overall: dict[str, Any] = {}
    for group in GROUPS:
        group_rounds = [item for item in rounds if item["group"] == group]
        overall[group] = _aggregate(group_rounds)
        by_group_point[group] = {}
        for k in crash_points:
            point_rounds = [item for item in group_rounds if item["crash_after_k"] == k]
            by_group_point[group][str(k)] = _aggregate(point_rounds)
    return {
        "overall": overall,
        "by_group_and_crash_point": by_group_point,
        "comparison": {
            "total_repeated_steps": {
                group: overall[group]["total_repeated_steps"] for group in GROUPS
            },
            "total_duplicate_side_effects": {
                group: overall[group]["total_duplicate_side_effects"] for group in GROUPS
            },
            "correct_rate": {group: overall[group]["correct_rate"] for group in GROUPS},
        },
    }


def _make_temp_root() -> Path:
    """Create an isolated temporary directory under tempfile.gettempdir().

    ``tempfile.mkdtemp`` creates the directory with mode 0o700, which on newer
    Windows Python builds yields an owner-only ACL that the confined process
    token cannot write into.  Creating the directory with default inherited
    permissions keeps the experiment fully inside the platform temp area while
    remaining writable, and it is cleaned up in the caller's ``finally`` block.
    """
    base = Path(tempfile.gettempdir())
    for _ in range(100):
        candidate = base / f"exp65-task-recovery-{uuid.uuid4().hex}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("could not allocate a temporary experiment directory")


def run_experiment(
    *,
    n: int = N,
    crash_points: list[int] | None = None,
    rounds: int = ROUNDS,
    step_sleep_ms: int = STEP_SLEEP_MS,
    lease_seconds: float = LEASE_SECONDS,
) -> dict[str, Any]:
    crash_points = list(CRASH_POINTS if crash_points is None else crash_points)
    for k in crash_points:
        if not 0 < k < n:
            raise ValueError(f"crash point must satisfy 0 < k < n, got k={k}, n={n}")
    # Warm the parent-side runtime imports before any round timing starts.
    _load_dag()
    _security_context()
    round_records: list[dict[str, Any]] = []
    root_dir = _make_temp_root()
    try:
        for group in GROUPS:
            for k in crash_points:
                for round_index in range(1, rounds + 1):
                    round_records.append(
                        _run_round(
                            group=group,
                            crash_after_k=k,
                            round_index=round_index,
                            n=n,
                            step_sleep_ms=step_sleep_ms,
                            lease_seconds=lease_seconds,
                            root_dir=root_dir,
                        )
                    )
    finally:
        shutil.rmtree(root_dir, ignore_errors=True)
    crash = summarize_rounds(round_records, crash_points)
    return {
        "experiment": "exp65-d3-task-recovery",
        "mechanism_layer": {
            "level": "DAG task-level persistence",
            "store": "SqliteTaskGraphStore (SQLite, WAL)",
            "scheduler": "LightDAG scheduler (aegis_agent/dag/scheduler.py)",
            "recovery_semantics": (
                "Completed steps persist as DAGTaskStatus.VERIFIED; on recovery the "
                "scheduler skips VERIFIED tasks and claims only READY tasks whose "
                "dependencies are VERIFIED. An attempt claimed by a terminated process "
                "is expired after its lease expires (SqliteTaskGraphStore.expire_attempts) "
                "and re-claimed as a new attempt."
            ),
            "scope_boundary": (
                "Task-level DAG persistence only; not a general Agent checkpoint and "
                "no intra-task progress checkpointing."
            ),
        },
        "parameters": {
            "n": n,
            "crash_points": crash_points,
            "rounds_per_point": rounds,
            "step_sleep_ms": step_sleep_ms,
            "lease_seconds": lease_seconds,
            "crash_exit_code": CRASH_EXIT_CODE,
            "groups": {
                "A": "ablation baseline: ignore/clear persisted DAG progress, rerun all N steps",
                "B": "existing mechanism: resume persisted DAG run, run only unfinished steps",
            },
            "timing_definitions": {
                "recovery_ms": (
                    "measured inside the recovery child process from before opening/"
                    "clearing the persistent store until the scheduler run finishes "
                    "(excludes Python interpreter start-up)"
                ),
                "total_ms": (
                    "whole round wall time in the parent process: crash child launch, "
                    "termination, recovery child launch and completion, and final validation"
                ),
            },
            "crash_simulation": (
                "true subprocess termination: the crash child executes steps 1..k, then "
                "abruptly calls os._exit(42) at the entry of step k+1 before its side effect"
            ),
            "side_effect_log": (
                "isolated per-round text file with one step number per line, appended and "
                "fsync'ed by the worker before the fixed 20ms sleep"
            ),
        },
        "rounds": round_records,
        "summary": crash,
    }


def _print_summary(results: dict[str, Any]) -> None:
    summary = results["summary"]
    comparison = summary["comparison"]
    print("exp65-d3 task-level recovery experiment")
    print(f"  N={results['parameters']['n']} k={results['parameters']['crash_points']} "
          f"R={results['parameters']['rounds_per_point']} "
          f"step_sleep_ms={results['parameters']['step_sleep_ms']}")
    for group in GROUPS:
        overall = summary["overall"][group]
        print(
            f"  Group {group}: rounds={overall['rounds']} "
            f"repeated_steps={overall['total_repeated_steps']} "
            f"duplicate_side_effects={overall['total_duplicate_side_effects']} "
            f"correct_rate={overall['correct_rate']} "
            f"mean_recovery_ms={overall['mean_recovery_ms']} "
            f"sum_recovery_ms={overall['sum_recovery_ms']} "
            f"mean_total_ms={overall['mean_total_ms']}"
        )
        for k, point in summary["by_group_and_crash_point"][group].items():
            print(
                f"    Group {group} k={k}: rounds={point['rounds']} "
                f"sum_repeated_steps={point['total_repeated_steps']} "
                f"sum_duplicate_side_effects={point['total_duplicate_side_effects']} "
                f"mean_recovery_ms={point['mean_recovery_ms']} "
                f"mean_total_ms={point['mean_total_ms']}"
            )
    print(
        "  Totals: "
        f"repeated_steps A={comparison['total_repeated_steps']['A']} "
        f"B={comparison['total_repeated_steps']['B']}; "
        f"duplicate_side_effects A={comparison['total_duplicate_side_effects']['A']} "
        f"B={comparison['total_duplicate_side_effects']['B']}; "
        f"correct_rate A={comparison['correct_rate']['A']} "
        f"B={comparison['correct_rate']['B']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment #65 D3 task recovery")
    parser.add_argument("--child", choices=["crash", "recover"], default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    if args.child is not None:
        if not args.config:
            parser.error("--child requires --config")
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if args.child == "crash":
            _child_crash(config)
        else:
            _child_recover(config)
        return 0

    results = run_experiment()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_summary(results)
    print(f"  results written to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())