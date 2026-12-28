import asyncio
import pytest
from aegis_agent.dag import SqliteTaskGraphStore
from aegis_agent.operations import DurableOperations, OperationUnknown, operation_scope
from tests.test_ledger_minimal import new_control_store


def test_unknown_intent_blocks_replay_across_reopen(tmp_path):
    path = tmp_path / 'dag.db'
    store = SqliteTaskGraphStore(path)
    operations = DurableOperations(store)
    calls = []
    async def invoke():
        calls.append('external-success')
        raise ConnectionError('response lost')
    with pytest.raises(OperationUnknown):
        asyncio.run(operations.execute('stable-business-key', {'action': 'send'}, invoke))
    reopened = DurableOperations(SqliteTaskGraphStore(path))
    with pytest.raises(OperationUnknown):
        asyncio.run(reopened.execute('stable-business-key', {'action': 'send'}, invoke))
    assert calls == ['external-success']
    reopened.reconcile('stable-business-key', result={'receipt': 'confirmed'}, evidence='external receipt 42')
    assert asyncio.run(reopened.execute('stable-business-key', {'action': 'send'}, invoke)) == {'receipt': 'confirmed'}
    assert calls == ['external-success']


def test_operation_key_cannot_be_reused_for_different_intent(tmp_path):
    operations = DurableOperations(SqliteTaskGraphStore(tmp_path / 'dag.db'))
    async def invoke():
        return 'ok'
    asyncio.run(operations.execute('key', {'amount': 1}, invoke))
    with pytest.raises(ValueError, match='intent'):
        asyncio.run(operations.execute('key', {'amount': 2}, invoke))


def test_mcp_uses_stable_scope_to_prevent_cross_attempt_replay(tmp_path):
    from tests.test_mcp_hardening import manager_for
    from tests.test_mcp_client_manager import FakeSession, mcp_tool
    calls = []
    class Session(FakeSession):
        async def call_tool(self, name, args):
            calls.append(name)
            raise ConnectionError('lost response')
    manager = manager_for({'remote': Session([mcp_tool()])})
    operations = DurableOperations(SqliteTaskGraphStore(tmp_path / 'dag.db'))
    async def scenario():
        for _ in range(2):
            with operation_scope(operations, 'tenant/run/task'):
                with pytest.raises(Exception):
                    await manager.call_tool('search_docs', {'query': 'x'})
    asyncio.run(scenario())
    assert calls == ['search_docs']


def test_ledger_freeze_failure_still_reports_unknown_and_blocks_replay(new_control_store):
    from aegis_agent.persistent.ledger import MinimalLedger
    store = new_control_store()
    ledger = MinimalLedger(store)
    operations = DurableOperations(store, ledger=ledger)
    def fail_freeze(*args, **kwargs):
        raise RuntimeError('ledger temporarily unavailable')
    ledger.freeze = fail_freeze
    async def invoke():
        raise ConnectionError('external response lost')
    with pytest.raises(OperationUnknown):
        asyncio.run(operations.execute('key', {'action': 'send'}, invoke))
    with pytest.raises(OperationUnknown):
        asyncio.run(operations.execute('key', {'action': 'send'}, invoke))


def test_reconcile_crash_between_intent_and_ledger_reservation(new_control_store):
    from aegis_agent.persistent.ledger import MinimalLedger
    from aegis_agent.security import canonical_digest
    store = new_control_store()
    ledger = MinimalLedger(store)
    operations = DurableOperations(store, ledger=ledger)
    with store.transaction() as db:
        db.execute('INSERT INTO aegis_operations VALUES(?,?,?,?,?,?)',
                   ('before-ledger', canonical_digest({'action': 'send'}), 'reserved', None, None, 0))
    operations.reconcile('before-ledger', result='confirmed', evidence='external confirmed receipt')
    assert ledger.get('before-ledger')['status'] == 'settled'
    async def must_not_run():
        raise AssertionError('must not dispatch')
    assert asyncio.run(operations.execute('before-ledger', {'action': 'send'}, must_not_run)) == 'confirmed'
