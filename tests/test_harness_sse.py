import asyncio
import pytest
from aegis_agent.service.store import SQLiteRunStore
from aegis_agent.service.event_batcher import EventBatcher


def new_run(store):
    return store.create_run('hello')[0].id


def test_commit_wakes_other_store_and_rollback_is_silent(tmp_path):
    path = tmp_path / 'runs.db'
    first, second = SQLiteRunStore(path), SQLiteRunStore(path)
    run = new_run(first)
    async def scenario():
        ticket = second.event_ticket(run)
        waiting = asyncio.create_task(second.wait_for_events(run, ticket, timeout=1))
        await asyncio.sleep(0)
        first.append_event(run, 'progress', {'x': 1})
        assert await waiting is True
        ticket = second.event_ticket(run)
        with pytest.raises(RuntimeError):
            with first._transaction() as db:
                first._append_event(db, run, 'not-committed', {})
                raise RuntimeError('rollback')
        assert await second.wait_for_events(run, ticket, timeout=.02) is False
        # Notify before the waiter subscribes: generation still prevents loss.
        first.append_event(run, 'committed-before-subscribe', {})
        assert await second.wait_for_events(run, ticket, timeout=.1) is True
    try:
        asyncio.run(scenario())
    finally:
        first.close()
        second.close()


def test_aggregation_before_sequence_and_critical_events_flush(tmp_path):
    with SQLiteRunStore(tmp_path / 'runs.db') as store:
        run = new_run(store)
        batcher = EventBatcher(store, max_items=10, max_delay=10)
        for text in ['a', 'b', 'c']:
            batcher.append(run, 'token.delta', {'text': text})
        assert len(store.list_events(run)) == 2  # queued + immediate first token
        batcher.append(run, 'approval.required', {'approval_id': 'a'})
        events = store.list_events(run)
        assert [e.seq for e in events] == [1, 2, 3, 4]
        assert events[1].payload['text'] == 'a'
        assert events[2].payload['text'] == 'bc'
        assert events[3].type == 'approval.required'
        batcher.close()


def test_aggregation_flush_timer_and_debug_sampling(tmp_path):
    import time
    with SQLiteRunStore(tmp_path / 'runs.db') as store:
        run = new_run(store)
        batcher = EventBatcher(store, max_delay=.02, debug_every=3)
        for i in range(7):
            batcher.append(run, 'debug.log', {'n': i})
        batcher.append(run, 'token.delta', {'text': 'first'})
        batcher.append(run, 'token.delta', {'text': 'second'})
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and not any(e.payload.get('text') == 'second' for e in store.list_events(run)):
            time.sleep(.01)
        assert any(e.payload.get('text') == 'second' for e in store.list_events(run))
        batcher.close()
        events = store.list_events(run)
        assert any(e.type == 'token.delta' for e in events)
        assert len([e for e in events if e.type == 'debug.log']) == 3


def test_terminal_status_flushes_buffer_before_terminal_sequence(tmp_path):
    with SQLiteRunStore(tmp_path / 'terminal.db') as store:
        run = new_run(store)
        assert store.claim_run(run)
        batcher = EventBatcher(store, max_delay=10)
        batcher.append(run, 'token.delta', {'text': 'first '})
        batcher.append(run, 'token.delta', {'text': 'last four'})
        store.mark_succeeded(run, 'done')
        events = store.list_events(run)
        assert events[-2].payload == {'text': 'last four'}
        assert events[-1].type == 'run.succeeded'
        assert [e.seq for e in events] == list(range(1, len(events) + 1))


def test_other_process_commit_sends_notification(tmp_path):
    import subprocess
    import sys
    with SQLiteRunStore(tmp_path / 'runs.db') as store:
        run = new_run(store)
        async def scenario():
            ticket = store.event_ticket(run)
            wait = asyncio.create_task(store.wait_for_events(run, ticket, timeout=3))
            await asyncio.sleep(.02)
            code = ('from aegis_agent.service.store import SQLiteRunStore; import sys; '
                    's=SQLiteRunStore(sys.argv[1]); s.append_event(sys.argv[2],"remote.commit",{}); s.close()')
            process = await asyncio.to_thread(subprocess.run,
                [sys.executable, '-c', code, store.path, run], capture_output=True, timeout=10)
            assert process.returncode == 0, process.stderr.decode(errors='replace')
            assert await wait is True
            assert store.list_events(run)[-1].type == 'remote.commit'
        asyncio.run(scenario())
