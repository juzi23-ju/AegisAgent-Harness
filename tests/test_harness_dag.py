import asyncio
import pytest
from aegis_agent.dag import CallableVerifier, DAGConfig, TaskOutcome, DAGRunStatus
from tests.test_lightdag import make_dag, spec, security


def test_dependency_fills_free_slot_before_unrelated_slow_task_finishes(tmp_path):
    async def scenario():
        child_started = asyncio.Event()
        dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
                       config=DAGConfig(max_concurrency=2, max_attempts_per_task=1))
        async def worker(context):
            name = context.task.spec.task_id
            if name == 'slow':
                await asyncio.wait_for(child_started.wait(), 3.0)
            elif name == 'child':
                child_started.set()
            return TaskOutcome.candidate(name)
        dag.register_worker('worker', worker)
        dag.create_run([spec('fast'), spec('slow'), spec('child', depends_on=('fast',))],
                       run_id='dynamic', context=security())
        result = await dag.arun('dynamic')
        assert result.status == DAGRunStatus.SUCCEEDED
        assert child_started.is_set()
    asyncio.run(scenario())


def test_long_attempt_renews_task_and_scheduler_lease(tmp_path):
    dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
                   config=DAGConfig(task_lease_seconds=.6, scheduler_lease_seconds=.6))
    async def worker(context):
        await asyncio.sleep(1.4)
        return TaskOutcome.candidate('root')
    dag.register_worker('worker', worker)
    dag.create_run([spec()], run_id='heartbeat', context=security())
    assert asyncio.run(dag.arun('heartbeat')).status == DAGRunStatus.SUCCEEDED


def test_attempt_deadline_prevents_infinite_renewal(tmp_path):
    dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
                   config=DAGConfig(task_timeout_seconds=.4, task_lease_seconds=.75,
                                    cancellation_grace_seconds=.3,
                                    max_attempts_per_task=1))
    async def worker(context):
        await asyncio.sleep(10)
        return TaskOutcome.candidate('too late')
    dag.register_worker('worker', worker)
    dag.create_run([spec()], run_id='bounded', context=security())
    assert asyncio.run(dag.arun('bounded')).status == DAGRunStatus.FAILED


def test_progress_timeout_requires_worker_progress(tmp_path):
    dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
                   config=DAGConfig(progress_timeout_seconds=.8, task_lease_seconds=1.5,
                                    max_attempts_per_task=1))
    async def worker(context):
        for _ in range(5):
            context.report_progress()
            await asyncio.sleep(.35)
        return TaskOutcome.candidate('root')
    dag.register_worker('worker', worker)
    dag.create_run([spec()], run_id='progress', context=security())
    assert asyncio.run(dag.arun('progress')).status == DAGRunStatus.SUCCEEDED


def test_verifier_is_covered_by_task_heartbeat(tmp_path):
    async def verify(request):
        await asyncio.sleep(2.1)
        return True
    dag = make_dag(tmp_path, CallableVerifier('verify', verify),
                   config=DAGConfig(task_lease_seconds=.9, scheduler_lease_seconds=.9))
    dag.register_worker('worker', lambda context: TaskOutcome.candidate('root'))
    dag.create_run([spec()], run_id='verify-heartbeat', context=security())
    assert asyncio.run(dag.arun('verify-heartbeat')).status == DAGRunStatus.SUCCEEDED


def test_stale_worker_result_is_retained_only_as_diagnostic(tmp_path):
    from datetime import datetime, timedelta, timezone
    dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
                   config=DAGConfig(max_attempts_per_task=1))
    async def worker(context):
        with dag.store._transaction() as db:
            attempt = dag.store._require_attempt_locked(db, context.attempt.attempt_id)
            attempt.lease_expires_at = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
            dag.store._save_attempt_locked(db, attempt)
        return TaskOutcome.candidate('stale-content')
    dag.register_worker('worker', worker)
    dag.create_run([spec()], run_id='stale', context=security())
    result = asyncio.run(dag.arun('stale'))
    assert result.status != DAGRunStatus.SUCCEEDED
    assert any(e.type == 'dag.attempt.late_result' for e in dag.events('stale'))
    assert not dag.store.list_artifacts('stale')


def test_cancellation_resistant_worker_does_not_hold_scheduler_past_grace(tmp_path):
    async def scenario():
        release = asyncio.Event()
        entered = asyncio.Event()
        dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True),
            config=DAGConfig(task_timeout_seconds=.5, cancellation_grace_seconds=.1,
                             max_attempts_per_task=1))
        async def worker(context):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return TaskOutcome.candidate('too-late')
        dag.register_worker('worker', worker)
        dag.create_run([spec()], run_id='resistant', context=security())
        execution = asyncio.create_task(dag.arun('resistant'))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2.5)
            done, _ = await asyncio.wait({execution}, timeout=2.5)
            assert execution in done
            assert execution.result().status == DAGRunStatus.FAILED
        finally:
            release.set()
            await asyncio.sleep(.1)
            await asyncio.wait_for(execution, timeout=2.5)
        assert not dag.store.list_artifacts('resistant')
    asyncio.run(scenario())


def test_legacy_config_digest_can_resume_with_default_new_limits(tmp_path):
    from aegis_agent.security import canonical_digest
    dag = make_dag(tmp_path, CallableVerifier('verify', lambda r: True))
    dag.register_worker('worker', lambda context: TaskOutcome.candidate('root'))
    run = dag.create_run([spec()], run_id='old-config', context=security())
    old_config = dag.config.to_dict()
    for key in ('task_timeout_seconds', 'progress_timeout_seconds', 'cancellation_grace_seconds'):
        old_config.pop(key)
    run.config_digest = canonical_digest(old_config)
    with dag.store._transaction() as db:
        dag.store._save_run_locked(db, run)
    assert asyncio.run(dag.arun('old-config')).status == DAGRunStatus.SUCCEEDED
