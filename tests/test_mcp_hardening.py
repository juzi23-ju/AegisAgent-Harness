import asyncio
from types import SimpleNamespace

import pytest

from aegis_agent.mcp_client_manager import MCPClientManager
from aegis_agent.tools import ToolRegistry
from tests.test_mcp_client_manager import FakeSession, mcp_tool


def manager_for(sessions, config=None, registry=None):
    manager = MCPClientManager({'mcpServers': config or {'remote': {
        'command': 'unused', 'args': [], 'reconnect_attempts': 2}}}, registry or ToolRegistry())
    async def create(server, config):
        manager.session = sessions[server]
        manager.server_sessions[server] = manager.session
    manager._create_session = create
    return manager


def test_remote_success_then_disconnect_is_unknown_and_never_replayed():
    calls = []
    class Session(FakeSession):
        async def call_tool(self, name, arguments):
            calls.append(name)
            raise ConnectionError('response lost after external success')
    manager = manager_for({'remote': Session([mcp_tool()])})
    with pytest.raises(Exception) as error:
        asyncio.run(manager.call_tool('search_docs', {'query': 'x'}))
    assert len(calls) == 1
    assert getattr(error.value, 'outcome', None) == 'unknown'


def test_bad_arguments_are_not_reconnected_or_dispatched():
    session = FakeSession([mcp_tool()])
    manager = manager_for({'remote': session})
    connects = []
    original = manager._create_session
    async def create(server, config):
        connects.append(server)
        await original(server, config)
    manager._create_session = create
    with pytest.raises(ValueError):
        asyncio.run(manager.call_tool('search_docs', {'query': 123}))
    assert len(connects) == 1


def test_final_public_name_collision_does_not_overwrite_first_server():
    config = {name: {'command': 'unused', 'args': [], 'namespace_tools': True,
                     'namespace': 'same'} for name in ('a', 'b')}
    manager = manager_for({name: FakeSession([mcp_tool()]) for name in config}, config)
    asyncio.run(manager.register_mcp_tool())
    assert manager._tool_owners['same__search_docs'] == 'a'
    assert any('collision' in e['message'].lower() for e in manager.last_mcp_errors)
    assert len(manager.tool_registry.openai_function_schemas) == 1


def test_refresh_keeps_old_snapshot_until_discovery_finishes_and_fails_closed():
    manager = manager_for({'remote': FakeSession([mcp_tool()])})
    assert asyncio.run(manager.register_mcp_tool())
    async def fail(server, config):
        assert 'search_docs' in manager.tool_registry.function_mappings
        raise ConnectionError('refresh unavailable')
    manager._create_session = fail
    assert asyncio.run(manager.refresh_tools('remote')) is False
    assert 'search_docs' not in manager.tool_registry.function_mappings


def test_registered_schema_preserves_nested_validation():
    tool = mcp_tool()
    tool.inputSchema['properties']['query'] = {'type': 'string', 'enum': ['allowed']}
    manager = manager_for({'remote': FakeSession([tool])})
    asyncio.run(manager.register_mcp_tool())
    assert manager.tool_registry.openai_function_schemas[0]['function']['parameters'] == tool.inputSchema


def test_cleanup_failure_after_result_does_not_repeat_remote_call():
    calls = []
    class Session(FakeSession):
        async def call_tool(self, name, args):
            calls.append(name)
            return await super().call_tool(name, args)
    manager = manager_for({'remote': Session([mcp_tool()])})
    async def fail_cleanup():
        raise RuntimeError('cleanup failed')
    manager.cleanup = fail_cleanup
    result = asyncio.run(manager.call_tool('search_docs', {'query': 'x'}))
    assert result['result'] == 'ok'
    assert calls == ['search_docs']


def test_cancelled_refresh_revokes_old_cached_callable():
    manager = manager_for({'remote': FakeSession([mcp_tool()])})
    asyncio.run(manager.register_mcp_tool())
    cached = manager.tool_registry.function_mappings['search_docs']
    async def cancel(server, config):
        raise asyncio.CancelledError
    manager._create_session = cancel
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(manager.refresh_tools('remote'))
    assert 'search_docs' not in manager.tool_registry.function_mappings
    with pytest.raises(ValueError, match='revoked'):
        asyncio.run(cached(query='x'))


def test_local_registration_during_refresh_is_preserved():
    manager = manager_for({'remote': FakeSession([mcp_tool()])})
    original = manager._create_session
    async def create(server, config):
        manager.tool_registry.function_mappings['local_added'] = lambda: 'local'
        manager.tool_registry.function_info['local_added'] = {'tool_name': 'local_added'}
        await original(server, config)
    manager._create_session = create
    asyncio.run(manager.register_mcp_tool())
    assert manager.tool_registry.function_mappings['local_added']() == 'local'


def test_host_read_only_tool_may_retry_transient_dispatch_failure():
    calls = []
    class Session(FakeSession):
        async def call_tool(self, name, args):
            calls.append(name)
            if len(calls) == 1:
                raise ConnectionError('read unavailable')
            return await super().call_tool(name, args)
    manager = manager_for({'remote': Session([mcp_tool()])}, {'remote': {
        'command': 'unused', 'args': [], 'reconnect_attempts': 1, 'read_only_tools': ['search_docs']}})
    assert asyncio.run(manager.call_tool('search_docs', {'query': 'x'}))['result'] == 'ok'
    assert len(calls) == 2


def test_cancelled_refresh_preserves_schema_of_local_replacement():
    manager = manager_for({'remote': FakeSession([mcp_tool()])})
    asyncio.run(manager.register_mcp_tool())
    local_schema = {'type': 'function', 'function': {'name': 'search_docs', 'description': 'local'}}
    async def cancel(server, config):
        manager.tool_registry.function_mappings['search_docs'] = lambda: 'local'
        manager.tool_registry.openai_function_schemas = [local_schema]
        raise asyncio.CancelledError
    manager._create_session = cancel
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(manager.refresh_tools())
    assert manager.tool_registry.function_mappings['search_docs']() == 'local'
    assert manager.tool_registry.openai_function_schemas == [local_schema]


def test_bound_callable_rejects_changed_server_identity():
    manager = manager_for({'remote': FakeSession([mcp_tool()])})
    asyncio.run(manager.register_mcp_tool())
    cached = manager.tool_registry.function_mappings['search_docs']
    manager.config['mcpServers']['remote']['command'] = 'replacement-server'
    with pytest.raises(ValueError, match='configuration changed'):
        asyncio.run(cached(query='x'))
