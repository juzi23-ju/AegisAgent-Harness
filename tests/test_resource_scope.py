import asyncio
from types import SimpleNamespace
import pytest
from tests.test_ledger_minimal import new_control_store
from aegis_agent.persistent.ledger import BudgetLedger, LedgerLimitExceeded
from aegis_agent import resources
from aegis_agent.resources import ResourceScope, resource_scope, run_async_resource, model_call


def test_model_tool_and_mcp_share_atomic_account(new_control_store):
    ledger = BudgetLedger(new_control_store())
    ledger.open('run', limits={'model_calls': 1, 'tool_calls': 1, 'tokens': 100})
    scope = ResourceScope(ledger, 'run', timeout=2, token_reservation=100)
    async def scenario():
        async def remote():
            return 'done'
        async def tool():
            return await run_async_resource('mcp', remote)
        with resource_scope(scope):
            result = model_call(lambda **kwargs: SimpleNamespace(usage=SimpleNamespace(total_tokens=5)))
            assert result.usage.total_tokens == 5
            assert await run_async_resource('tool', tool) == 'done'
            with pytest.raises(LedgerLimitExceeded):
                await run_async_resource('tool', tool)
    asyncio.run(scenario())
    snapshot = ledger.snapshot('run')
    assert snapshot['used']['model_calls'] == 1
    assert snapshot['used']['tool_calls'] == 1
    assert snapshot['used']['tokens'] == 5


def test_resource_deadline_and_missing_usage_fail_closed(new_control_store, monkeypatch):
    # The two guards are independent: runner load/SQLite I/O must not make
    # the deadline expire before the missing-usage budget assertion.
    now = [100.0]
    monkeypatch.setattr(resources, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    ledger = BudgetLedger(new_control_store())
    ledger.open('run', limits={'tokens': 100})
    scope = ResourceScope(ledger, 'run', timeout=.02, token_reservation=100)
    with resource_scope(scope):
        model_call(lambda **kwargs: SimpleNamespace(usage=None))
        with pytest.raises(LedgerLimitExceeded):
            model_call(lambda **kwargs: None)
    called = []
    async def slow():
        called.append(True)
        await asyncio.sleep(1)
    now[0] += .03
    with resource_scope(scope):
        with pytest.raises(TimeoutError):
            asyncio.run(run_async_resource('tool', slow))
    assert called == []


def test_model_stream_settles_only_after_consumption(new_control_store):
    ledger = BudgetLedger(new_control_store())
    ledger.open('run', limits={'tokens': 100})
    scope = ResourceScope(ledger, 'run', timeout=1, token_reservation=100)
    with resource_scope(scope):
        stream = model_call(lambda **kwargs: iter([SimpleNamespace(usage=SimpleNamespace(total_tokens=7))]), stream=True)
        assert ledger.snapshot('run')['reserved']['tokens'] == 100
        list(stream)
    assert ledger.snapshot('run')['used']['tokens'] == 7


def test_shared_seconds_budget_is_reserved_before_dispatch(new_control_store):
    ledger = BudgetLedger(new_control_store())
    ledger.open('run', limits={'seconds': .01})
    scope = ResourceScope(ledger, 'run', timeout=1)
    called = []
    async def invoke():
        called.append(1)
    with resource_scope(scope):
        with pytest.raises(LedgerLimitExceeded):
            asyncio.run(run_async_resource('tool', invoke))
    assert called == []


def test_model_returning_stream_after_deadline_closes_it(new_control_store, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(resources, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    ledger = BudgetLedger(new_control_store())
    ledger.open('run')
    scope = ResourceScope(ledger, 'run', timeout=.02)
    closed = []
    class Stream:
        def close(self):
            closed.append(True)
    def create(**kwargs):
        now[0] += .04
        return Stream()
    with resource_scope(scope):
        with pytest.raises(TimeoutError):
            model_call(create, stream=True)
    assert closed == [True]
