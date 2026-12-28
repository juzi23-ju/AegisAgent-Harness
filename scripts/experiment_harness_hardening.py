"""Controlled local measurements and a real post-effect process crash.

Run from repository root: python scripts/experiment_harness_hardening.py --output PATH
No model, network service or real external account is used. The external effect
fixture is a separate durable file and is explicitly NOT external exactly-once.
"""
import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path
import os
import platform
import sqlite3
import subprocess
import sys
import time
import random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegis_agent.dag import (LightDAG, SqliteTaskGraphStore, DAGConfig, LocalArtifactStore,
                             CallableVerifier, TaskSpec, TaskOutcome)
from aegis_agent.operations import DurableOperations, OperationUnknown
from aegis_agent.service.store import SQLiteRunStore
from aegis_agent.service.event_batcher import EventBatcher
from aegis_agent.sqlite_retry import retry_sqlite_init
from tests.test_lightdag import security

BASE = 'b1bd99a7736f06d1ed35c188227ca6877311288c'


def old_scheduler():
    source = subprocess.check_output(['git', 'show', BASE + ':aegis_agent/dag/scheduler.py'], cwd=ROOT).decode()
    namespace = {'__package__': 'aegis_agent.dag', '__name__': 'aegis_agent.dag._baseline_scheduler'}
    exec(compile(source, BASE + '/scheduler.py', 'exec'), namespace)
    return namespace['LightDAG'], source


async def dag_measure(cls, directory, concurrency):
    durations = {'fast': .003, 'slow': .06, 'child1': .025, 'child2': .025}
    dag = cls(store=SqliteTaskGraphStore(directory / 'dag.db'),
        artifact_store=LocalArtifactStore(directory / 'artifacts'),
        verifiers={'v': CallableVerifier('v', lambda r: True)},
        config=DAGConfig(max_concurrency=concurrency))
    intervals = []
    async def worker(context):
        name = context.task.spec.task_id
        start = time.perf_counter()
        await asyncio.sleep(durations[name])
        intervals.append({'task': name, 'start': start, 'end': time.perf_counter()})
        return TaskOutcome.candidate(name)
    dag.register_worker('w', worker)
    tasks = [TaskSpec(task_id=name, goal=name, acceptance_contract={}, worker_key='w', verifier_key='v',
        depends_on=() if name in ('fast', 'slow') else ('fast',) if name == 'child1' else ('child1',))
        for name in durations]
    dag.create_run(tasks, run_id='bench', context=security())
    started, cpu = time.perf_counter(), time.process_time()
    result = await dag.arun('bench')
    elapsed, used_cpu = time.perf_counter() - started, time.process_time() - cpu
    dag.store.close()
    return {'elapsed_seconds': elapsed, 'cpu_seconds': used_cpu, 'status': result.status.value,
        'slot_utilization': sum(i['end'] - i['start'] for i in intervals) / (concurrency * elapsed),
        'intervals': [{**i, 'start': i['start'] - started, 'end': i['end'] - started} for i in intervals]}


async def idle_sse(directory, connections, mode, duration=.25):
    with SQLiteRunStore(directory / 'events.db') as store:
        run = store.create_run('idle')[0].id
        cursor = store.latest_event_seq(run)
        counts = [0] * connections
        started, cpu = time.perf_counter(), time.process_time()
        async def consumer(index):
            # Leave a tiny tail margin: Windows' coarse loop clock may complete
            # sub-millisecond sleeps immediately and otherwise spin at the edge.
            while time.perf_counter() - started < duration - .005:
                ticket = store.event_ticket(run)
                await asyncio.to_thread(store.list_events, run, cursor)
                counts[index] += 1
                remaining = max(0, duration - (time.perf_counter() - started))
                if mode == 'poll':
                    await asyncio.sleep(min(.05, remaining))
                else:
                    await store.wait_for_events(run, ticket, timeout=min(1., remaining))
        await asyncio.gather(*(consumer(i) for i in range(connections)))
        return {'connections': connections, 'mode': mode, 'duration_seconds': time.perf_counter() - started,
                'cpu_seconds': time.process_time() - cpu, 'event_queries': sum(counts), 'queries_by_connection': counts}


def crash_child(directory):
    store = SqliteTaskGraphStore(directory / 'crash.db')
    operations = DurableOperations(store)
    async def effect():
        with (directory / 'external-effect.jsonl').open('a') as stream:
            stream.write(json.dumps({'receipt': 'fixture-success'}) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os._exit(73)  # external success, before local settlement
    asyncio.run(operations.execute('stable-business-key', {'operation': 'fixture'}, effect))


async def crash_measure(directory):
    directory.mkdir(parents=True)
    child = subprocess.run([sys.executable, __file__, '--crash-child', str(directory)], cwd=ROOT, capture_output=True)
    operations = DurableOperations(SqliteTaskGraphStore(directory / 'crash.db'))
    replays = []
    async def duplicate():
        replays.append(1)
        return 'duplicate'
    unknown = False
    try:
        await operations.execute('stable-business-key', {'operation': 'fixture'}, duplicate)
    except OperationUnknown:
        unknown = True
    operations.reconcile('stable-business-key', result={'receipt': 'fixture-success'}, evidence='fixture external-effect.jsonl')
    receipt = await operations.execute('stable-business-key', {'operation': 'fixture'}, duplicate)
    operations.store.close()
    return {'child_exit': child.returncode, 'unknown_after_reopen': unknown,
        'automatic_replays': len(replays), 'external_effect_count': len((directory / 'external-effect.jsonl').read_text().splitlines()),
        'reconciled_result': receipt, 'child_stderr': child.stderr.decode(errors='replace')}


def aggregate_measure(directory):
    results = []
    for mode in ('raw', 'aggregate'):
        with SQLiteRunStore(directory / (mode + '.db')) as store:
            run = store.create_run('aggregate')[0].id
            assert store.claim_run(run)
            emitter = EventBatcher(store, max_delay=10) if mode == 'aggregate' else store
            started = time.perf_counter()
            for _ in range(100):
                if mode == 'aggregate':
                    emitter.append(run, 'token.delta', {'text': 'x'})
                else:
                    emitter.append_event(run, 'token.delta', {'text': 'x'})
            store.mark_succeeded(run, 'done')
            events = store.list_events(run, limit=1000)
            results.append({'mode': mode, 'events': len(events), 'elapsed_seconds': time.perf_counter() - started,
                'serialized_bytes': sum(len(json.dumps(e.to_dict()).encode()) for e in events),
                'contiguous': [e.seq for e in events] == list(range(1, len(events) + 1)),
                'token_characters': sum(len(e.payload.get('text', '')) for e in events if e.type == 'token.delta')})
    return results


def sqlite_child(directory, mode, index):
    (directory / f'ready-{index}').touch()
    until = time.monotonic() + 15
    while not (directory / 'start').exists():
        if time.monotonic() > until:
            raise TimeoutError('contention barrier did not open')
        time.sleep(.005)
    attempts = [0]
    def operation():
        attempts[0] += 1
        db = sqlite3.connect(directory / 'contention.db', timeout=0)
        try:
            db.execute('BEGIN IMMEDIATE')
            time.sleep(.01)
            db.execute('INSERT INTO writes VALUES(?)', (index,))
            db.commit()
        finally:
            db.close()
    started = time.perf_counter()
    retry_sqlite_init(operation, base_delay=.005, max_delay=.05,
                      random=(lambda: 1.) if mode == 'fixed' else random.Random(index).random)
    print(json.dumps({'index': index, 'attempts': attempts[0], 'elapsed_seconds': time.perf_counter() - started}))


def sqlite_measure(directory, mode, writers=8):
    directory.mkdir()
    db = sqlite3.connect(directory / 'contention.db')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE writes(id INTEGER PRIMARY KEY)')
    db.commit()
    db.close()
    processes = [subprocess.Popen([sys.executable, __file__, '--sqlite-child', str(directory),
        '--mode', mode, '--index', str(i)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for i in range(writers)]
    try:
        until = time.monotonic() + 15
        while len(list(directory.glob('ready-*'))) < writers:
            if time.monotonic() > until:
                raise TimeoutError('contention children did not reach barrier')
            time.sleep(.01)
        (directory / 'start').touch()
        records = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=20)
            records.append({'exit': process.returncode, 'stderr': stderr,
                            'measurement': json.loads(stdout) if process.returncode == 0 else stdout})
        return {'mode': mode, 'writers': writers, 'seed': 'writer index', 'records': records}
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


async def main(output):
    output.mkdir(parents=True, exist_ok=False)
    baseline, source = old_scheduler()
    (output / 'baseline-scheduler.py.txt').write_text(source, encoding='utf-8')
    results = {'baseline_commit': BASE, 'working_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        'environment': {'python': sys.version, 'platform': platform.platform(),
                        'packages': {name: importlib.metadata.version(name) for name in ('mcp', 'fastapi', 'pytest')}},
        'config': {'repeats': 3, 'dag_concurrency': [2, 4], 'sse_connections': [8, 32], 'sse_window_seconds': .25,
                   'sse_poll_seconds': .05, 'sse_fallback_seconds': 1., 'external_effect': 'local durable fixture only'},
        'dag': [], 'sse_idle': []}
    for concurrency in (2, 4):
        for repeat in range(3):
            for label, cls in (('batch', baseline), ('dynamic', LightDAG)):
                directory = output / f'dag-{concurrency}-{repeat}-{label}'
                directory.mkdir()
                results['dag'].append({'mode': label, 'concurrency': concurrency, 'repeat': repeat,
                                      **await dag_measure(cls, directory, concurrency)})
    for connections in (8, 32):
        for mode in ('poll', 'notify'):
            directory = output / f'sse-{connections}-{mode}'
            directory.mkdir()
            results['sse_idle'].append(await idle_sse(directory, connections, mode))
    results['crash'] = await crash_measure(output / 'crash')
    results['aggregation'] = aggregate_measure(output)
    results['sqlite_contention'] = [await asyncio.to_thread(sqlite_measure, output / ('sqlite-' + mode), mode)
                                    for mode in ('fixed', 'jitter')]
    (output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'output': str(output), 'crash': results['crash'], 'aggregation': results['aggregation']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--crash-child', type=Path)
    parser.add_argument('--sqlite-child', type=Path)
    parser.add_argument('--mode', choices=['fixed', 'jitter'])
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.sqlite_child:
        sqlite_child(args.sqlite_child, args.mode, args.index)
    elif args.crash_child:
        crash_child(args.crash_child)
    elif args.output:
        asyncio.run(main(args.output.resolve()))
    else:
        parser.error('--output is required')
