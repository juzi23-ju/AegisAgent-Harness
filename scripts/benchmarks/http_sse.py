"""Production SSE endpoint over real loopback TCP, in an isolated fixture process.

Control routes exist only in this benchmark server. No real model or account.
"""
import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmarks.common import distribution, metadata, save_json

MODES = ('poll_raw', 'notify_raw', 'notify_aggregate')
SCENARIOS = ('idle', 'active', 'tokens', 'recovery')


def run_distribution(values):
    """Run-level samples are reported as median/range, never a five-run P95."""
    result = distribution(values)
    result.pop('p95', None)
    return result


class SSEParser:
    def __init__(self):
        self.buffer = b''

    def feed(self, chunk):
        self.buffer = (self.buffer + chunk).replace(b'\r\n', b'\n')
        frames = []
        while b'\n\n' in self.buffer:
            raw, self.buffer = self.buffer.split(b'\n\n', 1)
            fields, data = {}, []
            for line in raw.decode('utf-8').splitlines():
                if not line or line.startswith(':') or ':' not in line:
                    continue
                key, value = line.split(':', 1)
                value = value.removeprefix(' ')
                if key == 'data':
                    data.append(value)
                else:
                    fields[key] = value
            if data:
                frames.append({'seq': int(fields['id']), 'type': fields.get('event', 'message'),
                               'data': json.loads('\n'.join(data))})
        return frames


def fixture_app(directory, mode, *, shared_reads=True, first_token_immediate=True):
    from fastapi import Body, HTTPException
    from aegis_agent.service import create_app
    from aegis_agent.service.store import SQLiteRunStore
    from aegis_agent.service.notifications import EventNotifier
    from aegis_agent.service.event_batcher import EventBatcher

    class QuietNotifier(EventNotifier):
        def ticket(self, run_id):
            return None
        def publish(self, run_ids):
            pass

    class MeasuredStore(SQLiteRunStore):
        def __init__(self):
            self.counter_lock = threading.Lock()
            self.select_events = self.select_all = self.list_calls = self.http_requests = 0
            self.commits = {}
            self.pending = []
            super().__init__(directory / 'events.db', event_buffer_size=10000,
                             event_notifier=QuietNotifier() if mode == 'poll_raw' else None)
            original = self.event_notifier.publish
            def publish(run_ids):
                committed = time.perf_counter_ns()
                for run, seq in self.pending:
                    self.commits[seq] = committed
                original(run_ids)
            self.event_notifier.publish = publish
            self._conn.set_trace_callback(self.trace)

        def trace(self, sql):
            sql = ' '.join(sql.upper().split())
            if sql.startswith('SELECT'):
                with self.counter_lock:
                    self.select_all += 1
                    if 'FROM EVENTS' in sql:
                        self.select_events += 1

        @contextmanager
        def _transaction(self):
            with super()._transaction() as connection:
                self.pending = []
                yield connection

        def _append_event(self, *args, **kwargs):
            event = super()._append_event(*args, **kwargs)
            self.pending.append((event.run_id, event.seq))
            return event

        def list_events(self, *args, **kwargs):
            with self.counter_lock:
                self.list_calls += 1
            return super().list_events(*args, **kwargs)

        def counters(self):
            with self.counter_lock:
                return {'event_select_queries': self.select_events, 'all_select_queries': self.select_all,
                    'list_events_calls': self.list_calls, 'http_sse_requests': self.http_requests,
                    'server_cpu_seconds': time.process_time() - self.cpu_start,
                    'window_seconds': (time.perf_counter_ns() - self.window_start) / 1e9}

    store = MeasuredStore()
    app = create_app(store, runner=lambda *_: 'unused fixture', start=False,
                     poll_interval=.05 if mode == 'poll_raw' else 1., heartbeat_interval=5.,
                     sse_shared_reads=shared_reads)
    # ExecutionService constructs a batcher; direct Store fixture writes choose
    # raw/aggregate explicitly so that this is a controlled ablation.
    batcher = EventBatcher(store, first_token_immediate=first_token_immediate) if mode == 'notify_aggregate' else None
    run = store.create_run({'benchmark': 'real-loopback-http'})[0].id
    assert store.claim_run(run)
    store.cpu_start, store.window_start = time.process_time(), time.perf_counter_ns()
    state = {'producer': None, 'producer_error': None, 'first_emit_ns': None, 'server': None}

    @app.middleware('http')
    async def count_http(request, call_next):
        if request.url.path.endswith('/events'):
            with store.counter_lock:
                store.http_requests += 1
        return await call_next(request)

    @app.get('/benchmark/ready')
    def ready():
        return {'run_id': run, 'producer_alive': bool(state['producer'] and state['producer'].is_alive())}

    @app.post('/benchmark/reset')
    def reset():
        with store.counter_lock:
            store.select_events = store.select_all = store.list_calls = 0
            store.cpu_start, store.window_start = time.process_time(), time.perf_counter_ns()
        return {'start_ns': store.window_start}

    @app.get('/benchmark/counters')
    def counters():
        return store.counters()

    @app.post('/benchmark/produce')
    def produce(body: dict = Body(...)):
        if state['producer'] and state['producer'].is_alive():
            raise HTTPException(409, 'fixture producer already running')
        def emit():
            try:
                state['first_emit_ns'] = state['first_emit_ns'] or time.perf_counter_ns()
                count, start = int(body['count']), int(body.get('start', 0))
                for i in range(start, start + count):
                    if body.get('tokens'):
                        event_type, payload = 'token.delta', {'text': chr(97 + i % 26)}
                    else:
                        event_type, payload = 'custom.tick', {'tick': i}
                    if batcher:
                        batcher.append(run, event_type, payload)
                    else:
                        store.append_event(run, event_type, payload)
                    if i + 1 < start + count:
                        time.sleep(float(body.get('interval', .01)))
                if body.get('finish'):
                    store.mark_succeeded(run, {'fixture': 'done'})
            except BaseException as error:
                state['producer_error'] = type(error).__name__ + ': ' + str(error)
        thread = threading.Thread(target=emit, daemon=True)
        state['producer'] = thread
        thread.start()
        return {'started': True}

    @app.post('/benchmark/finish')
    def finish():
        store.mark_succeeded(run, {'fixture': 'done'})
        return {'finished': True}

    @app.get('/benchmark/snapshot')
    def snapshot():
        measured = store.counters()  # exclude the truth-inspection query below
        events = store.list_events(run, limit=10000)
        return {'measurement': measured, 'events': [event.to_dict() for event in events],
                'commits_ns': dict(store.commits), 'first_emit_ns': state['first_emit_ns'],
                'producer_error': state['producer_error']}

    @app.post('/benchmark/shutdown')
    def shutdown():
        if state['server']:
            state['server'].should_exit = True
        return {'stopping': True}
    return app, state


def serve(directory, mode, *, shared_reads=True, first_token_immediate=True):
    import uvicorn
    directory = Path(directory)
    os.environ['AEGIS_MAX_SSE_CONNECTIONS'] = '128'
    app, state = fixture_app(directory, mode, shared_reads=shared_reads, first_token_immediate=first_token_immediate)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port,
        access_log=False, log_level='warning', timeout_graceful_shutdown=2))
    state['server'] = server
    save_json(directory / 'server.json', {'port': port, 'pid': os.getpid()})
    server.run(sockets=[sock])


async def run_case(directory, *, scenario, clients, mode, idle_seconds=2., events=120,
                   shared_reads=True, first_token_immediate=True):
    import httpx
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if scenario not in SCENARIOS or mode not in MODES or clients < 1 or events < 3:
        raise ValueError('invalid HTTP SSE fixture configuration')
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('AEGIS_', 'OPENAI_', 'BAILIAN_'))}
    env['PYTHONPATH'] = str(ROOT)
    log = (directory / 'server.log').open('w', encoding='utf-8')
    command = [sys.executable, __file__, '--server', str(directory), '--mode', mode]
    if not shared_reads:
        command.append('--no-shared-reads')
    if not first_token_immediate:
        command.append('--legacy-first-token')
    process = subprocess.Popen(command,
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base_url, live_tasks = None, []
    outputs = [{'frames': [], 'bytes': 0, 'errors': [], 'connections': [], 'first_token_ns': None,
                'replay_completed_ns': None} for _ in range(clients)]
    started_parent = time.perf_counter_ns()
    try:
        deadline = time.monotonic() + 15
        while not (directory / 'server.json').exists():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('HTTP fixture did not start; inspect server.log')
            await asyncio.sleep(.025)
        port = json.loads((directory / 'server.json').read_text())['port']
        base_url = f'http://127.0.0.1:{port}'
        timeout = httpx.Timeout(15., connect=3.)
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout, trust_env=False) as control:
            while True:
                try:
                    response = await control.get('/benchmark/ready')
                    response.raise_for_status()
                    run_id = response.json()['run_id']
                    break
                except httpx.HTTPError:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise
                    await asyncio.sleep(.025)

            async def subscribe(index, ready, *, cursor=None, stop_ticks=None, replay_through=None):
                output = outputs[index]
                headers = {'Last-Event-ID': str(cursor)} if cursor is not None else {}
                parser, ticks = SSEParser(), 0
                try:
                    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                        connection = {'request_started_ns': time.perf_counter_ns(),
                                      'reconnect': cursor is not None, 'first_frame_ns': None}
                        output['connections'].append(connection)
                        async with client.stream('GET', base_url + f'/runs/{run_id}/events', headers=headers) as stream:
                            connection['headers_received_ns'] = time.perf_counter_ns()
                            stream.raise_for_status()
                            async for chunk in stream.aiter_raw():
                                output['bytes'] += len(chunk)
                                received = time.perf_counter_ns()
                                for frame in parser.feed(chunk):
                                    connection['first_frame_ns'] = connection['first_frame_ns'] or received
                                    frame.update(received_ns=received,
                                        phase='replay' if replay_through is not None and frame['seq'] <= replay_through else 'live')
                                    output['frames'].append(frame)
                                    if replay_through is None and frame['type'] == 'run.running':
                                        ready.set()
                                    if replay_through is not None and frame['seq'] >= replay_through:
                                        output['replay_completed_ns'] = output['replay_completed_ns'] or received
                                        ready.set()
                                    if frame['type'] == 'token.delta':
                                        output['first_token_ns'] = output['first_token_ns'] or received
                                    if frame['type'] == 'custom.tick':
                                        ticks += 1
                                        if stop_ticks is not None and ticks >= stop_ticks:
                                            return
                                    if frame['type'] in ('run.succeeded', 'run.failed', 'run.cancelled', 'run.unknown'):
                                        return
                except Exception as error:
                    output['errors'].append(type(error).__name__ + ': ' + str(error))
                finally:
                    ready.set()

            async def all_ready(ready):
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), 12)
                if any(output['errors'] for output in outputs):
                    raise RuntimeError('HTTP subscriber failed; raw client errors retained')

            async def produce(**body):
                response = await control.post('/benchmark/produce', json=body)
                response.raise_for_status()

            async def wait_producer():
                until = time.monotonic() + 15
                while (await control.get('/benchmark/ready')).json()['producer_alive']:
                    if time.monotonic() >= until:
                        raise TimeoutError('HTTP fixture producer stalled')
                    await asyncio.sleep(.01)

            first_ticks = max(1, events // 3) if scenario == 'recovery' else None
            ready = [asyncio.Event() for _ in range(clients)]
            live_tasks = [asyncio.create_task(subscribe(i, ready[i], stop_ticks=first_ticks)) for i in range(clients)]
            await all_ready(ready)
            response = await control.post('/benchmark/reset')
            response.raise_for_status()
            reconnect_started = None
            measured = None
            if scenario == 'idle':
                await asyncio.sleep(idle_seconds)
                measured = (await control.get('/benchmark/counters')).json()
                (await control.post('/benchmark/finish')).raise_for_status()
            elif scenario == 'recovery':
                await produce(start=0, count=first_ticks, interval=.01)
                await asyncio.wait_for(asyncio.gather(*live_tasks), 15)
                await wait_producer()
                gap = max(1, events // 4)
                await produce(start=first_ticks, count=gap, interval=.01)
                await wait_producer()
                cutoff = first_ticks + gap + 2  # run.created + run.running
                reconnect_started = time.perf_counter_ns()
                ready = [asyncio.Event() for _ in range(clients)]
                live_tasks = [asyncio.create_task(subscribe(i, ready[i], cursor=outputs[i]['frames'][-1]['seq'],
                    replay_through=cutoff)) for i in range(clients)]
                await all_ready(ready)
                await produce(start=first_ticks + gap, count=events - first_ticks - gap, interval=.01, finish=True)
            else:
                await produce(start=0, count=events, interval=.003 if scenario == 'tokens' else .01,
                              tokens=scenario == 'tokens', finish=True)
            await asyncio.wait_for(asyncio.gather(*live_tasks), 20)
            snapshot = (await control.get('/benchmark/snapshot')).json()
            measured = measured or snapshot['measurement']
            truth = snapshot['events']
            commits = {int(key): value for key, value in snapshot['commits_ns'].items()}
            expected_sequences = [event['seq'] for event in truth]
            delays, first_token, replay = [], [], []
            lost = duplicates = out_of_order = 0
            complete = text_complete = data_complete = True
            expected_text = ''.join(chr(97 + i % 26) for i in range(events)) if scenario == 'tokens' else ''
            for output in outputs:
                sequences = [frame['seq'] for frame in output['frames']]
                lost += len(set(expected_sequences) - set(sequences))
                duplicates += len(sequences) - len(set(sequences))
                out_of_order += sum(right < left for left, right in zip(sequences, sequences[1:]))
                complete &= sequences == expected_sequences and bool(output['frames']) and output['frames'][-1]['type'] == 'run.succeeded'
                text = ''.join(frame['data'].get('payload', {}).get('text', '') for frame in output['frames'] if frame['type'] == 'token.delta')
                text_complete &= text == expected_text
                ticks = [frame['data'].get('payload', {}).get('tick') for frame in output['frames'] if frame['type'] == 'custom.tick']
                data_complete &= ticks == (list(range(events)) if scenario in ('active', 'recovery') else [])
                for frame in output['frames']:
                    if frame['type'] in ('custom.tick', 'token.delta') and frame['phase'] == 'live':
                        delays.append((frame['received_ns'] - commits[frame['seq']]) / 1e6)
                if output['first_token_ns'] is not None:
                    first_token.append((output['first_token_ns'] - snapshot['first_emit_ns']) / 1e6)
                if output['replay_completed_ns'] is not None:
                    replay.append((output['replay_completed_ns'] - reconnect_started) / 1e6)
            measured['event_select_queries_per_second'] = measured['event_select_queries'] / measured['window_seconds']
            record = {'scenario': scenario, 'clients': clients, 'mode': mode, 'measurement': measured,
                'settings': {'shared_reads': shared_reads, 'first_token_immediate': first_token_immediate},
                'actual_http_requests': snapshot['measurement']['http_sse_requests'],
                'sse_body_bytes': sum(output['bytes'] for output in outputs),
                'committed_events': len(truth), 'committed_token_events': sum(e['type'] == 'token.delta' for e in truth),
                'delivery_ms': distribution(delays), 'delivery_samples_ms': delays,
                'first_token_ms': distribution(first_token), 'replay_completion_ms': distribution(replay),
                'replay_samples_ms': replay,
                'lost': lost, 'duplicates': duplicates, 'out_of_order': out_of_order,
                'all_complete': bool(complete and not snapshot['producer_error'] and not any(o['errors'] for o in outputs)),
                'text_complete': bool(text_complete), 'data_complete': bool(data_complete),
                'headers_ms': distribution([(c['headers_received_ns'] - c['request_started_ns']) / 1e6 for o in outputs
                                            for c in o['connections'] if 'headers_received_ns' in c]),
                'first_frame_ms': distribution([(c['first_frame_ns'] - c['request_started_ns']) / 1e6 for o in outputs
                                                for c in o['connections'] if c['first_frame_ns'] is not None]),
                'clients_raw': outputs, 'server_snapshot': snapshot,
                'total_parent_seconds': (time.perf_counter_ns() - started_parent) / 1e9}
            save_json(directory / 'result.json', record)
            return record
    except BaseException as error:
        save_json(directory / 'failure.json', {'error_type': type(error).__name__, 'error': str(error), 'clients': outputs})
        raise
    finally:
        for task in live_tasks:
            if not task.done():
                task.cancel()
        if live_tasks:
            await asyncio.gather(*live_tasks, return_exceptions=True)
        if base_url and process.poll() is None:
            try:
                async with httpx.AsyncClient(timeout=2., trust_env=False) as shutdown_client:
                    await shutdown_client.post(base_url + '/benchmark/shutdown')
            except Exception:
                pass
        try:
            await asyncio.to_thread(process.wait, timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            await asyncio.to_thread(process.wait, timeout=3)
        log.close()


async def run_matrix(output, *, clients=(1, 8, 32), repeats=5, idle_seconds=2., events=120):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    info = metadata(['aegis_agent/service/app.py', 'aegis_agent/service/store.py',
        'aegis_agent/service/event_batcher.py', 'aegis_agent/service/notifications.py', 'scripts/benchmarks/http_sse.py'])
    info['config'] = {'clients': list(clients), 'repeats': repeats, 'idle_seconds': idle_seconds, 'events': events,
        'transport': 'HTTP/1.1 over real loopback TCP, dedicated Uvicorn child per run',
        'baseline': 'same production app with notifier disabled and 50ms polling',
        'notification': 'same production app with default notifier and 1s fallback polling',
        'mode_order': 'rotate by repeat', 'max_sse_connections': 128,
        'latency': 'after COMMIT/before notify -> complete client SSE frame, same host perf_counter_ns',
        'bytes': 'SSE response body bytes; excludes HTTP/chunk/TLS/IP framing',
        'cpu': 'server process CPU only; short-sample clock granularity limits interpretation'}
    save_json(output / 'metadata.json', info)
    rows, summaries = [], []
    with (output / 'raw.jsonl').open('x', encoding='utf-8') as raw:
        for scenario in SCENARIOS:
            for count in clients:
                modes = list(MODES if scenario == 'tokens' else MODES[:2])
                condition_rows = []
                for repeat in range(repeats):
                    order = modes[repeat % len(modes):] + modes[:repeat % len(modes)]
                    for position, mode in enumerate(order):
                        directory = output / 'runs' / f'{scenario}-n{count}-r{repeat}-{mode}'
                        record = await run_case(directory, scenario=scenario, clients=count, mode=mode,
                                                idle_seconds=idle_seconds, events=events)
                        record.update(repeat=repeat, order=position)
                        raw.write(json.dumps(record, allow_nan=False) + '\n')
                        raw.flush()
                        rows.append(record)
                        condition_rows.append(record)
                        if not record['all_complete'] or not record['text_complete'] or not record['data_complete'] or record['delivery_ms']['min'] is not None and record['delivery_ms']['min'] < 0:
                            raise RuntimeError('HTTP SSE benchmark correctness failed; retain raw result and server logs')
                for mode in modes:
                    selected = [row for row in condition_rows if row['mode'] == mode]
                    delays = [value for row in selected for value in row['delivery_samples_ms']]
                    summary = {'scenario': scenario, 'clients': count, 'mode': mode, 'runs': len(selected),
                        'event_queries_per_second': run_distribution([r['measurement']['event_select_queries_per_second'] for r in selected]),
                        'sse_body_bytes': run_distribution([r['sse_body_bytes'] for r in selected]),
                        'server_cpu_seconds': run_distribution([r['measurement']['server_cpu_seconds'] for r in selected]),
                        'delivery_event_ms': distribution(delays),
                        'run_delivery_p95_ms': [r['delivery_ms']['p95'] for r in selected],
                        'run_first_frame_p95_ms': [r['first_frame_ms']['p95'] for r in selected],
                        'first_token_ms': run_distribution([value for r in selected for value in
                            [o['first_token_ns'] and (o['first_token_ns'] - r['server_snapshot']['first_emit_ns']) / 1e6 for o in r['clients_raw']] if value is not None]),
                        'replay_completion_ms': run_distribution([value for r in selected for value in r['replay_samples_ms']]),
                        'lost': sum(r['lost'] for r in selected), 'duplicates': sum(r['duplicates'] for r in selected),
                        'out_of_order': sum(r['out_of_order'] for r in selected), 'all_complete': all(r['all_complete'] for r in selected)}
                    summaries.append(summary)
                save_json(output / 'progress.json', {'completed_runs': len(rows), 'completed_conditions': len(summaries),
                    'last': {'scenario': scenario, 'clients': count}})
                print(f'HTTP SSE {scenario}/n{count}: {repeats} repeats x {len(modes)} modes complete', flush=True)
    result = {'schema_version': 1, 'metadata': info, 'runs': len(rows), 'summaries': summaries,
              'raw_source': 'raw.jsonl', 'all_complete': all(row['all_complete'] for row in rows)}
    save_json(output / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--no-shared-reads', action='store_true')
    parser.add_argument('--legacy-first-token', action='store_true')
    args = parser.parse_args()
    serve(args.server, args.mode, shared_reads=not args.no_shared_reads,
          first_token_immediate=not args.legacy_first_token)
