"""Paired scheduler comparison: identical workloads, stores, policies and verifier."""
import asyncio
import json
import math
from pathlib import Path
import random
import time

from aegis_agent.capabilities import CapabilityRisk, PermissionSet
from aegis_agent.dag import LightDAG, SqliteTaskGraphStore, DAGConfig, LocalArtifactStore, CallableVerifier, TaskSpec, TaskOutcome
from aegis_agent.security import SecurityContext
from scripts.experiment_harness_hardening import old_scheduler
from .common import distribution, metadata, save_json, summarize_pairs

SHAPES = ('chain', 'wide', 'fork_join', 'skewed_branches', 'tree', 'layered')
DISTRIBUTIONS = ('uniform', 'heavy_tail')


def workload(shape, duration_distribution, seed):
    if shape not in SHAPES or duration_distribution not in DISTRIBUTIONS:
        raise ValueError('unknown DAG workload')
    rng = random.Random(seed)
    tasks = []
    def add(name, dependencies=()):
        duration = .015 if duration_distribution == 'uniform' else max(.005, min(.09, rng.lognormvariate(math.log(.012), 1.1)))
        tasks.append({'id': name, 'depends_on': list(dependencies), 'duration_seconds': duration})
    if shape == 'chain':
        for i in range(16):
            add(f't{i:02}', () if i == 0 else (f't{i-1:02}',))
    elif shape == 'wide':
        for i in range(24):
            add(f't{i:02}')
    elif shape == 'fork_join':
        add('root')
        for i in range(12):
            add(f'branch{i:02}', ('root',))
        add('join', tuple(f'branch{i:02}' for i in range(12)))
    elif shape == 'skewed_branches':
        for branch, length in enumerate((7, 5, 4, 3, 2, 1, 1, 1)):
            for step in range(length):
                add(f'b{branch}s{step}', () if step == 0 else (f'b{branch}s{step-1}',))
    elif shape == 'tree':
        for i in range(31):
            add(f't{i:02}', () if i == 0 else (f't{(i-1)//2:02}',))
    elif shape == 'layered':
        for layer in range(4):
            for i in range(6):
                dependencies = () if layer == 0 else tuple(f'l{layer-1}t{k}' for k in sorted(rng.sample(range(6), rng.randint(1, 3))))
                add(f'l{layer}t{i}', dependencies)
    return tasks


class TimedGraphStore(SqliteTaskGraphStore):
    def __init__(self, path):
        self.verified_at = {}
        self.claimed_at = {}
        super().__init__(path)

    def claim_ready_task(self, *args, **kwargs):
        claim = super().claim_ready_task(*args, **kwargs)
        if claim:
            self.claimed_at[claim[0].spec.task_id] = time.perf_counter()
        return claim

    def publish_artifact(self, manifest, *args, **kwargs):
        result = super().publish_artifact(manifest, *args, **kwargs)
        self.verified_at[manifest.task_id] = time.perf_counter()
        return result


async def measure(cls, directory, tasks, concurrency):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    store = TimedGraphStore(directory / 'dag.db')
    dag = cls(store=store, artifact_store=LocalArtifactStore(directory / 'artifacts'),
        verifiers={'v': CallableVerifier('v', lambda request: True)}, config=DAGConfig(max_concurrency=concurrency))
    intervals = []
    by_id = {task['id']: task for task in tasks}
    async def worker(context):
        task = by_id[context.task.spec.task_id]
        ready = max((store.verified_at[key] for key in task['depends_on']), default=started)
        begin = time.perf_counter()
        await asyncio.sleep(task['duration_seconds'])
        intervals.append({'task': task['id'], 'ready_seconds': ready - started,
            'start_seconds': begin - started, 'end_seconds': time.perf_counter() - started})
        return TaskOutcome.candidate(task['id'])
    dag.register_worker('w', worker)
    specs = [TaskSpec(task_id=t['id'], goal=t['id'], acceptance_contract={}, worker_key='w', verifier_key='v',
                      depends_on=tuple(t['depends_on'])) for t in tasks]
    context = SecurityContext(user_id='fixture', tenant_id='fixture', project_id='benchmark',
        permissions=PermissionSet(allowed=frozenset({'dag.task.execute'}), max_risk=CapabilityRisk.SENSITIVE))
    try:
        dag.create_run(specs, run_id='benchmark', context=context)
        started, cpu = time.perf_counter(), time.process_time()
        result = await dag.arun('benchmark')
        elapsed, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
        for interval in intervals:
            interval['verified_seconds'] = store.verified_at[interval['task']] - started
            interval['claimed_seconds'] = store.claimed_at[interval['task']] - started
        waits = [(i['start_seconds'] - i['ready_seconds']) * 1000 for i in intervals]
        occupied = sum(i['verified_seconds'] - i['claimed_seconds'] for i in intervals)
        busy = sum(i['end_seconds'] - i['start_seconds'] for i in intervals)
        paths = {}
        for task in tasks:
            paths[task['id']] = task['duration_seconds'] + max((paths[d] for d in task['depends_on']), default=0)
        return {'status': result.status.value, 'verified_tasks': len(store.verified_at), 'tasks': len(tasks),
            'edges': sum(len(t['depends_on']) for t in tasks), 'elapsed_seconds': elapsed,
            'cpu_seconds': cpu_seconds, 'worker_slot_utilization': busy / (concurrency * elapsed),
            'claimed_slot_utilization': occupied / (concurrency * elapsed), 'ready_to_start_ms': distribution(waits),
            'requested_critical_path_seconds': max(paths.values()),
            'requested_work_seconds': sum(t['duration_seconds'] for t in tasks), 'intervals': intervals}
    except BaseException as error:
        save_json(directory / 'failure.json', {'error_type': type(error).__name__, 'error': str(error),
            'intervals': intervals, 'verified_at': store.verified_at, 'claimed_at': store.claimed_at,
            'workload': tasks, 'concurrency': concurrency})
        raise
    finally:
        store.close()


async def run_matrix(output, *, shapes=SHAPES, distributions=DISTRIBUTIONS, concurrency=(1, 2, 4, 8), repeats=10, seed=20261226):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    baseline, source = old_scheduler()
    (output / 'baseline-scheduler.py.txt').write_text(source, encoding='utf-8')
    info = metadata(['aegis_agent/dag/scheduler.py', 'aegis_agent/dag/store.py', 'aegis_agent/dag/models.py',
                     'scripts/benchmarks/dag_matrix.py', 'scripts/benchmarks/common.py'])
    info['config'] = {'shapes': list(shapes), 'duration_distributions': list(distributions), 'concurrency': list(concurrency),
        'repeats': repeats, 'seed': seed, 'pair_order': 'alternating by repeat', 'warmup_runs_excluded': 2,
        'ready_definition': 'after all dependency artifacts verified/published, or run start for source tasks',
        'workload': 'synthetic asynchronous sleep; persistence and verification are real',
        'utilization': 'worker elapsed/claimed slot occupancy, not CPU utilization'}
    save_json(output / 'metadata.json', info)
    warmup = [{'id': 'warmup', 'depends_on': [], 'duration_seconds': .005}]
    for label, cls in [('batch', baseline), ('dynamic', LightDAG)]:
        await measure(cls, output / ('warmup-' + label), warmup, 1)
    rows, summaries = [], []
    with (output / 'raw.jsonl').open('x', encoding='utf-8') as raw:
        for shape in shapes:
            for dist in distributions:
                for slots in concurrency:
                    case_rows = []
                    for repeat in range(repeats):
                        workload_seed = seed + SHAPES.index(shape) * 10000 + DISTRIBUTIONS.index(dist) * 1000 + repeat
                        tasks = workload(shape, dist, workload_seed)
                        modes = [('batch', baseline), ('dynamic', LightDAG)]
                        if repeat % 2:
                            modes.reverse()
                        for order, (mode, cls) in enumerate(modes):
                            record = {'shape': shape, 'distribution': dist, 'concurrency': slots, 'repeat': repeat,
                                'seed': workload_seed, 'mode': mode, 'order': order, 'workload': tasks}
                            directory = output / 'runs' / f'{shape}-{dist}-{slots}-{repeat}-{mode}'
                            try:
                                record.update(await measure(cls, directory, tasks, slots))
                            except BaseException as error:
                                record.update(status='error', error_type=type(error).__name__, error=str(error))
                                raw.write(json.dumps(record, allow_nan=False) + '\n')
                                raw.flush()
                                raise
                            raw.write(json.dumps(record, allow_nan=False) + '\n')
                            raw.flush()
                            if record['status'] != 'succeeded' or record['verified_tasks'] != len(tasks):
                                raise RuntimeError('DAG benchmark failed correctness; failed observation retained in raw.jsonl')
                            rows.append(record)
                            case_rows.append(record)
                    summary = {'shape': shape, 'distribution': dist, 'concurrency': slots, **summarize_pairs(case_rows)}
                    summaries.append(summary)
                    save_json(output / 'progress.json', {'completed_conditions': len(summaries), 'completed_runs': len(rows), 'last': summary})
                    print(f"DAG {shape}/{dist}/c{slots}: {repeats} pairs, median reduction {summary['median_paired_reduction_pct']:.1f}%", flush=True)
    result = {'schema_version': 1, 'metadata': info, 'runs': len(rows), 'summaries': summaries,
              'raw_source': 'raw.jsonl', 'all_verified': all(r['verified_tasks'] == r['tasks'] for r in rows)}
    save_json(output / 'results.json', result)
    return result
