import asyncio
from types import SimpleNamespace

import pytest

from aegis_agent.service.event_batcher import EventBatcher
from aegis_agent.service.store import SQLiteRunStore


def test_first_nonempty_token_is_durable_immediately_then_rest_batches(tmp_path):
    with SQLiteRunStore(tmp_path / 'tokens.db') as store:
        run = store.create_run('fixture')[0].id
        batcher = EventBatcher(store, max_delay=10)
        batcher.append(run, 'token.delta', {'text': ''})
        first = batcher.append(run, 'token.delta', {'text': 'a'})
        assert first is not None
        assert ''.join(e.payload.get('text', '') for e in store.list_events(run)) == 'a'
        count = len(store.list_events(run))
        batcher.append(run, 'token.delta', {'text': 'b'})
        batcher.append(run, 'token.delta', {'text': 'c'})
        assert len(store.list_events(run)) == count
        batcher.flush(run)
        assert ''.join(e.payload.get('text', '') for e in store.list_events(run)) == 'abc'


def test_first_token_tracking_is_per_run_and_legacy_mode_can_be_reproduced(tmp_path):
    with SQLiteRunStore(tmp_path / 'runs.db') as store:
        first, second = [store.create_run(str(i))[0].id for i in range(2)]
        batcher = EventBatcher(store, max_delay=10)
        assert batcher.append(first, 'token.delta', {'text': 'a'}) is not None
        assert batcher.append(second, 'token.delta', {'text': 'b'}) is not None
        batcher.close()
        legacy = EventBatcher(store, max_delay=10, first_token_immediate=False)
        assert legacy.append(first, 'token.delta', {'text': 'c'}) is None
        legacy.close()


def test_shared_reads_singleflight_copy_and_generation_invalidation():
    from aegis_agent.service.event_reader import SSEReadCoordinator
    calls = []
    async def scenario():
        coordinator = SSEReadCoordinator(max_age=1)
        async def fetch():
            calls.append(1)
            await asyncio.sleep(.02)
            return [{'payload': {'text': 'a'}}]
        try:
            results = await asyncio.gather(*(coordinator.read(('run', 0, 100, 1), fetch) for _ in range(32)))
            assert calls == [1]
            results[0][0]['payload']['text'] = 'mutated'
            assert results[1][0]['payload']['text'] == 'a'
            await coordinator.read(('run', 0, 100, 2), fetch)
            assert len(calls) == 2
        finally:
            await coordinator.close()
    asyncio.run(scenario())


def test_cancelled_waiter_does_not_cancel_shared_query():
    from aegis_agent.service.event_reader import SSEReadCoordinator
    async def scenario():
        coordinator = SSEReadCoordinator()
        started, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def fetch():
            calls.append(1)
            started.set()
            await release.wait()
            return ['result']
        owner = asyncio.create_task(coordinator.read(('r', 0, 1, 0), fetch))
        await started.wait()
        other = asyncio.create_task(coordinator.read(('r', 0, 1, 0), fetch))
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        release.set()
        assert await other == ['result']
        assert len(calls) == 1
        await coordinator.close()
    asyncio.run(scenario())


def test_shared_reads_ttl_failures_and_budgets():
    from aegis_agent.service.event_reader import SSEReadCoordinator
    async def scenario():
        clock = [0.]
        coordinator = SSEReadCoordinator(max_age=.025, max_entries=2, max_bytes=40, clock=lambda: clock[0])
        calls = []
        async def fetch():
            calls.append(1)
            return ['small']
        await coordinator.read(('run', 0, 1, 0), fetch)
        clock[0] = .026
        await coordinator.read(('run', 0, 1, 0), fetch)
        assert len(calls) == 2
        for key in range(5):
            await coordinator.read(('run', key, 1, 0), fetch)
        stats = coordinator.stats()
        assert stats['entries'] <= 2 and stats['bytes'] <= 40
        async def fail():
            raise ValueError('fixture failure')
        with pytest.raises(ValueError):
            await coordinator.read(('failure', 0, 1, 0), fail)
        assert await coordinator.read(('failure', 0, 1, 0), fetch) == ['small']
        await coordinator.close()
    asyncio.run(scenario())


def test_shared_reader_limits_pending_work_and_closes_evicted_queries():
    from aegis_agent.service.event_reader import SSEReadCoordinator
    async def scenario():
        coordinator = SSEReadCoordinator(max_entries=2)
        release = asyncio.Event()
        calls = []
        async def fetch():
            calls.append(1)
            await release.wait()
            return ['done']
        tasks = [asyncio.create_task(coordinator.read(('r', i, 1, 0), fetch)) for i in range(8)]
        await asyncio.sleep(.02)
        assert len(calls) == 2
        assert coordinator.stats()['pending'] <= 2
        await coordinator.close()
        await asyncio.gather(*tasks, return_exceptions=True)
    asyncio.run(scenario())


def test_terminal_race_does_not_reuse_cached_empty_batch(monkeypatch):
    import httpx
    from aegis_agent.service import create_app, RunStatus
    from tests.test_r8_sse_nonblocking import _SlowFakeService, _FakeEvent
    for name in ('AEGIS_SERVICE_TOKEN', 'AEGIS_SERVICE_TOKENS', 'AEGIS_REQUIRE_AUTH'):
        monkeypatch.delenv(name, raising=False)
    service = _SlowFakeService(sleep_seconds=0)
    service.store = SimpleNamespace(event_ticket=lambda run: 0)
    def get(run_id):
        service.get_calls += 1
        return SimpleNamespace(owner='local-dev', status=RunStatus.running if service.get_calls == 1 else RunStatus.succeeded)
    def events(*args, **kwargs):
        service.list_calls += 1
        return [] if service.list_calls == 1 else [_FakeEvent(1, terminal=True)]
    service.get, service.list_events = get, events
    app = create_app(service=service)
    # Never let TTL hide a terminal-read race in this test.
    app.state.sse_read_coordinator.clock = lambda: 0.
    async def scenario():
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://fixture') as client:
                response = await asyncio.wait_for(client.get('/runs/fixture/events'), .5)
                assert response.status_code == 200
                assert 'event: run.succeeded' in response.text
                assert service.list_calls <= 3
        finally:
            await app.state.sse_read_coordinator.close()
    asyncio.run(scenario())


def test_shared_reader_never_reuses_a_task_from_another_event_loop():
    from aegis_agent.service.event_reader import SSEReadCoordinator
    coordinator = SSEReadCoordinator(max_age=10)
    calls = []
    async def fetch():
        calls.append(1)
        return [len(calls)]
    assert asyncio.run(coordinator.read(('r', 0, 1, 0), fetch)) == [1]
    assert asyncio.run(coordinator.read(('r', 0, 1, 0), fetch)) == [2]
    asyncio.run(coordinator.close())


def test_primed_shared_cache_does_not_bypass_owner_or_expired_cursor(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from aegis_agent.service import create_app
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    monkeypatch.setenv('AEGIS_SERVICE_TOKENS', 'alice:fixture-a,bob:fixture-b')
    monkeypatch.setenv('AEGIS_REQUIRE_AUTH', '1')
    store = SQLiteRunStore(tmp_path / 'private.db')
    run = store.create_run('alice-private', owner='alice')[0].id
    store.claim_run(run)
    store.mark_succeeded(run, 'alice-private-result')
    app = create_app(store, start=False)
    app.state.sse_read_coordinator.max_age = 10
    alice, bob = {'Authorization': 'Bearer fixture-a'}, {'Authorization': 'Bearer fixture-b'}
    with TestClient(app) as client:
        primed = client.get(f'/runs/{run}/events', headers=alice)
        assert primed.status_code == 200 and 'alice-private-result' in primed.text
        forbidden = client.get(f'/runs/{run}/events', headers=bob)
        assert forbidden.status_code == 404 and 'alice-private' not in forbidden.text
        store.event_buffer_size = 1
        store.append_event(run, 'custom.after', {})
        assert client.get(f'/runs/{run}/events', headers=alice).status_code == 410


def test_failed_first_append_does_not_consume_immediate_first_token(tmp_path, monkeypatch):
    with SQLiteRunStore(tmp_path / 'retry.db') as store:
        run = store.create_run('fixture')[0].id
        batcher = EventBatcher(store, max_delay=10)
        original = store.append_event
        def fail(*args, **kwargs):
            raise RuntimeError('append did not commit')
        monkeypatch.setattr(store, 'append_event', fail)
        with pytest.raises(RuntimeError):
            batcher.append(run, 'token.delta', {'text': 'a'})
        monkeypatch.setattr(store, 'append_event', original)
        assert batcher.append(run, 'token.delta', {'text': 'a'}) is not None


def test_real_http_fixture_can_reproduce_legacy_aggregation(tmp_path):
    from scripts.benchmarks.http_sse import run_case
    record = asyncio.run(run_case(tmp_path, scenario='tokens', clients=2, mode='notify_aggregate',
        events=24, shared_reads=False, first_token_immediate=False))
    assert record['all_complete'] and record['text_complete']
    assert record['settings'] == {'shared_reads': False, 'first_token_immediate': False}
    first = next(event for event in record['server_snapshot']['events'] if event['type'] == 'token.delta')
    assert len(first['payload']['text']) > 1
