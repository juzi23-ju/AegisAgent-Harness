#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
作者: [weego/WXAI-Team]
最后更新: 2026-02-20
"""

import re
import inspect
import asyncio
from copy import deepcopy
from jsonschema import Draft202012Validator
from .operations import current_operation_scope
from .security import canonical_digest
from .resources import run_async_resource
from .mcp_policy import (admitted_schema, validate_parameters, validate_endpoint,
                         sandbox_command, configured_secrets, redact)
from functools import partial
from typing import Optional, Dict, Any

from contextlib import AsyncExitStack
from .tools import ToolRegistry  # 关键修改：从当前包导入

_MCP_IMPORT_ERROR = None
try:
    from mcp import ClientSession, StdioServerParameters
except ModuleNotFoundError as error:
    if error.name != "mcp":
        raise
    _MCP_IMPORT_ERROR = error
else:
    from mcp.client.sse import sse_client
    from mcp.client.stdio import stdio_client
    try:
        from mcp.client.streamable_http import streamablehttp_client
    except ImportError:  # removed in mcp 2.x; very old SDKs have no Streamable HTTP
        streamablehttp_client = None
    try:
        # Newer SDKs put headers on the httpx client instead of a keyword argument.
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client
    except ImportError:
        streamable_http_client = None
        create_mcp_http_client = None


class MCPOutcomeUnknown(RuntimeError):
    """Dispatch may have completed remotely; reconciliation is required."""
    outcome = "unknown"


class MCPClientManager:
    """增强版MCP客户端管理器"""

    def __init__(self, config: dict, tool_registry: ToolRegistry, credential_provider: Any = None):
        if _MCP_IMPORT_ERROR is not None:
            raise ImportError("MCP connections require the optional dependency: pip install 'aegis-agent-harness[mcp]'") from _MCP_IMPORT_ERROR
        self.config = config
        self.tool_registry = tool_registry
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.server_sessions = {}
        self.last_mcp_errors = []
        self.credential_provider = credential_provider
        self._registered_tools: Dict[str, set[str]] = {}
        self._tool_owners: Dict[str, str] = {}
        self._tool_bindings = {}
        self.registry_version = 0
        self._io_lock = asyncio.Lock()
        self._credential_secrets = set()
        self._published_functions = {}

    async def _create_session(self, server_name: str, config: dict):
        """创建并管理会话上下文"""
        validate_endpoint(config)
        headers = dict(config.get('headers', {}))
        if self.credential_provider is not None:
            resolver = getattr(self.credential_provider, "headers", self.credential_provider)
            supplied = resolver(server_name, dict(config))
            if inspect.isawaitable(supplied):
                supplied = await supplied
            headers.update(dict(supplied or {}))
        self._credential_secrets.update(configured_secrets({'headers': headers}))
        transport_name = str(config.get("transport", "")).lower()
        if transport_name in {"streamable-http", "streamable_http", "http"}:
            if streamablehttp_client is not None:
                streams_context = streamablehttp_client(url=config['url'], headers=headers)
            elif streamable_http_client is not None and create_mcp_http_client is not None:
                http_client = await self.exit_stack.enter_async_context(create_mcp_http_client(headers=headers))
                streams_context = streamable_http_client(url=config['url'], http_client=http_client)
            else:
                raise RuntimeError("installed MCP SDK does not support Streamable HTTP")
            streams = await self.exit_stack.enter_async_context(streams_context)
            session_context = ClientSession(*streams[:2])
            self.session = await self.exit_stack.enter_async_context(session_context)
        elif 'url' in config:
            # SSE 服务器连接
            streams_context = sse_client(
                url=config['url'],
                headers=headers
            )
            streams = await self.exit_stack.enter_async_context(streams_context)
            session_context = ClientSession(*streams)
            self.session = await self.exit_stack.enter_async_context(session_context)
        else:
            # 标准输入输出服务器连接
            command, args = sandbox_command(config)
            server_params = StdioServerParameters(
                command=command,
                args=args,
                env=config.get("env")
            )
            transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            stdio, write = transport
            session_context = ClientSession(stdio, write)
            self.session = await self.exit_stack.enter_async_context(session_context)

        await self.session.initialize()
        self.server_sessions[server_name] = self.session

    async def cleanup(self):
        """清理所有会话资源"""
        await self.exit_stack.aclose()
        self.server_sessions.clear()
        self.session = None
        self.exit_stack = AsyncExitStack()

    async def register_mcp_tool(self) -> bool:
        async with self._io_lock:
            return await self._refresh_guarded(list(self.config['mcpServers']))

    async def _refresh_guarded(self, targets):
        try:
            return await self._refresh_snapshot(targets)
        except BaseException:
            removed = set().union(*(self._registered_tools.pop(t, set()) for t in targets))
            mappings = dict(self.tool_registry.function_mappings)
            info = dict(self.tool_registry.function_info)
            revoked = set()
            for name in removed:
                if mappings.get(name) is self._published_functions.get(name):
                    mappings.pop(name, None)
                    info.pop(name, None)
                    revoked.add(name)
                self._tool_owners.pop(name, None)
                self._tool_bindings.pop(name, None)
            schemas = [s for s in self.tool_registry.openai_function_schemas if s.get('function', {}).get('name') not in revoked]
            self.tool_registry.replace_snapshot(mappings, info, schemas)
            self.registry_version += 1
            raise

    async def _refresh_snapshot(self, targets) -> bool:
        """Discover privately, then publish with no intervening await.

        Failed discovery revokes that server's old tools. A cached callable also
        checks its binding at dispatch, so revocation cannot be bypassed.
        """
        self.last_mcp_errors.clear()
        info = dict(self.tool_registry.function_info)
        mappings = dict(self.tool_registry.function_mappings)
        schemas = list(self.tool_registry.openai_function_schemas)
        owners = dict(self._tool_owners)
        bindings = dict(self._tool_bindings)
        registered = {key: set(value) for key, value in self._registered_tools.items()}
        for server in targets:
            removed = registered.pop(server, set())
            for name in removed:
                info.pop(name, None)
                mappings.pop(name, None)
                owners.pop(name, None)
                bindings.pop(name, None)
            schemas = [s for s in schemas if s.get('function', {}).get('name') not in removed]
        count = 0
        for server in targets:
            config = self.config['mcpServers'].get(server)
            if config is None or config.get('disabled', False):
                continue
            staged = []
            try:
                await self._create_session(server, config)
                response = await self.server_sessions[server].list_tools()
                seen = set(mappings)
                for tool in response.tools:
                    raw = tool.name
                    namespace = re.sub(r'[^A-Za-z0-9_-]', '_', str(config.get('namespace') or server))
                    name = f'{namespace}__{raw}' if config.get('namespace_tools') or raw in seen else raw
                    if name in seen:
                        raise ValueError(f'final MCP tool name collision: {name}')
                    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
                        raise ValueError('invalid public MCP tool name')
                    schema = deepcopy(self._tool_input_schema(tool))
                    Draft202012Validator.check_schema(schema)
                    if schema.get('type') != 'object':
                        raise ValueError('MCP parameters must have object type')
                    required = schema.get('required', [])
                    description, public_schema = admitted_schema(server, config, tool, schema)
                    side_effect = 'read_only' if raw in config.get('read_only_tools', []) else 'unknown'
                    metadata = {'tool_name': name, 'tool_description': description,
                        'side_effect': side_effect, 'mcp_server': server, 'mcp_tool': raw,
                        'tool_params': [{'name': k, 'type': v.get('type', 'string'),
                            'description': v.get('description', v.get('title', '')),
                            'required': k in required} for k, v in public_schema.get('properties', {}).items()]}
                    binding = (server, raw, schema)
                    staged.append((name, metadata, binding, public_schema))
                    seen.add(name)
                for name, metadata, binding, public_schema in staged:
                    info[name] = metadata
                    mappings[name] = partial(self._call_tool_wrapper, tool_name=binding[1],
                        target_server=server, public_name=name, expected_schema=binding[2],
                        expected_server=canonical_digest(config))
                    schemas.append({'type': 'function', 'function': {'name': name,
                        'description': metadata['tool_description'], 'parameters': public_schema}})
                    owners[name] = server
                    bindings[name] = binding
                    registered.setdefault(server, set()).add(name)
                    count += 1
            except Exception as error:
                self._record_error(server, 'register_server', error)
            finally:
                await self._cleanup_safely(server)
        # Local registrations may have changed while discovery awaited I/O.
        local_mappings = {name: function for name, function in self.tool_registry.function_mappings.items()
                          if function is not self._published_functions.get(name)}
        conflicts = set(local_mappings) & set(owners)
        rejected = {owners[name] for name in conflicts}
        for server in rejected:
            self._record_error(server, 'register_server', ValueError('final MCP name collision with local registration'))
            for name in registered.pop(server, set()):
                owners.pop(name, None)
                bindings.pop(name, None)
        mcp_names = set(owners)
        mappings = {name: mappings[name] for name in mcp_names}
        mappings.update(local_mappings)
        info = {name: info[name] for name in mcp_names}
        info.update({name: self.tool_registry.function_info[name] for name in local_mappings
                     if name in self.tool_registry.function_info})
        schemas = [s for s in schemas if s.get('function', {}).get('name') in mcp_names]
        schemas += [s for s in self.tool_registry.openai_function_schemas if s.get('function', {}).get('name') in local_mappings]
        self.tool_registry.replace_snapshot(mappings, info, schemas)
        self._published_functions = {name: mappings[name] for name in mcp_names}
        self._tool_owners, self._tool_bindings, self._registered_tools = owners, bindings, registered
        self.registry_version += 1
        return any(registered.get(server) for server in targets)

    async def refresh_tools(self, server_name: str | None = None) -> bool:
        """Refresh MCP tool lists without leaving duplicate registrations."""
        async with self._io_lock:
            return await self._refresh_guarded([server_name] if server_name else list(self.config['mcpServers']))

    def _public_tool_name(self, server_name: str, config: dict, tool_name: str) -> str:
        namespace = re.sub(r"[^A-Za-z0-9_-]", "_", str(config.get("namespace") or server_name))
        namespaced = f"{namespace}__{tool_name}"
        if config.get("namespace_tools") or (
                tool_name in self.tool_registry.function_mappings
                and self._tool_owners.get(tool_name) != server_name
        ):
            return namespaced
        return tool_name

    async def _call_tool_wrapper(self, tool_name: str, target_server: str,
                                 public_name=None, expected_schema=None, expected_server=None, **kwargs):
        """参数转换适配器"""
        return await self.call_tool(
            tool_name=tool_name,
            arguments=kwargs,
            target_server=target_server, _public_name=public_name, _expected_schema=expected_schema,
            _expected_server=expected_server
        )

    async def call_tool(self, tool_name: str, arguments: dict, target_server: str = None,
                        *, _public_name=None, _expected_schema=None, _expected_server=None):
        async with self._io_lock:
            if _expected_server is not None and canonical_digest(self.config['mcpServers'].get(target_server)) != _expected_server:
                raise ValueError('MCP server configuration changed; refresh the caller schema')
            if _public_name and self._tool_bindings.get(_public_name) != (target_server, tool_name, _expected_schema):
                raise ValueError('MCP tool binding revoked or changed; refresh the caller schema')
            scope = current_operation_scope()
            read_only = target_server is not None and tool_name in self.config['mcpServers'].get(target_server, {}).get('read_only_tools', [])
            if scope and not read_only:
                operations, namespace = scope
                intent = {'scope': namespace, 'server': target_server, 'tool': tool_name,
                          'arguments_digest': canonical_digest(arguments)}
                return await operations.execute(canonical_digest(intent), intent,
                    lambda: self._call_tool_locked(tool_name, arguments, target_server, _expected_schema))
            return await self._call_tool_locked(tool_name, arguments, target_server, _expected_schema)

    async def _cleanup_safely(self, server):
        try:
            await self.cleanup()
        except Exception as error:
            self._record_error(server, 'cleanup', error)
            self.server_sessions.clear()
            self.session = None
            self.exit_stack = AsyncExitStack()

    async def _call_tool_locked(self, tool_name, arguments, target_server, expected_schema):
        self.last_mcp_errors.clear()
        for server, config in self.config['mcpServers'].items():
            if config.get('disabled') or (target_server and target_server != server):
                continue
            read_only = tool_name in config.get('read_only_tools', [])
            for attempt in range(max(1, int(config.get('reconnect_attempts', 0)) + 1)):
                dispatched = False
                phase = 'connect'
                try:
                    session = self.server_sessions.get(server)
                    if session is None:
                        await self._create_session(server, config)
                        session = self.server_sessions[server]
                    tools = await session.list_tools()
                    selected = next((t for t in tools.tools if t.name == tool_name), None)
                    if selected is None:
                        break
                    phase = 'validate'
                    schema = self._tool_input_schema(selected)
                    if expected_schema is not None and expected_schema != schema:
                        raise ValueError('MCP schema changed; refresh tools before calling')
                    self._validate_arguments(arguments, schema)
                    admitted_schema(server, config, selected, schema)
                    validate_parameters(config, tool_name, arguments)
                    phase = 'dispatch'
                    dispatched = True
                    result = await run_async_resource('mcp', lambda: session.call_tool(tool_name, arguments))
                    # Result formatting and resource cleanup can fail after success.
                    # They must never cause a second external dispatch.
                    phase = 'result'
                    return {'server': server, 'tool': tool_name,
                        'result': redact('\n'.join(getattr(item, 'text', '') for item in result.content),
                                         self._credential_secrets | set(configured_secrets(config)))}
                except BaseException as error:
                    if isinstance(error, (KeyboardInterrupt, SystemExit)):
                        raise
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    self._record_error(server, f'call_tool:{tool_name}', error)
                    if dispatched and (not read_only or phase == 'result'):
                        raise MCPOutcomeUnknown(f'MCP outcome unknown: {server}::{tool_name}; reconcile before retry') from error
                    if phase == 'validate':
                        raise ValueError(self._sanitize_error_message(str(error))) from error
                    if not isinstance(error, (ConnectionError, TimeoutError, OSError)):
                        break
                finally:
                    await self._cleanup_safely(server)
        raise ValueError(self._format_tool_not_found(tool_name))

    @staticmethod
    def _tool_input_schema(tool: Any) -> dict:
        schema = getattr(tool, "input_schema", None)
        if schema is None:
            schema = getattr(tool, "inputSchema", None)
        if not isinstance(schema, dict):
            raise TypeError("MCP tool input schema must be an object")
        return schema

    def _validate_arguments(self, arguments: dict, schema: dict):
        """简单参数校验"""
        errors = list(Draft202012Validator(schema).iter_errors(arguments))
        if errors:
            error = errors[0]
            path = '.'.join(str(part) for part in error.absolute_path)
            missing = [field for field in schema.get('required', []) if field not in arguments] if isinstance(arguments, dict) else []
            raise ValueError(f'invalid MCP arguments: {path or missing or "root"} ({error.validator})')

    def _record_error(self, server_name: str, phase: str, error: Exception):
        """记录MCP失败原因，避免把真实连接/执行失败伪装成工具不存在。"""
        self.last_mcp_errors.append({
            "server": server_name,
            "phase": phase,
            "error_type": type(error).__name__,
            "message": redact(self._sanitize_error_message(str(error)), self._credential_secrets |
                              set(configured_secrets(self.config['mcpServers'].get(server_name, {})))),
        })

    def _format_tool_not_found(self, tool_name: str) -> str:
        if not self.last_mcp_errors:
            return f"工具 {tool_name} 在可用服务器中未找到"

        details = "; ".join(
            f"{item['server']}::{item['phase']} -> {item['error_type']}: {item['message']}"
            for item in self.last_mcp_errors[:3]
        )
        if len(self.last_mcp_errors) > 3:
            details += f"; ... {len(self.last_mcp_errors) - 3} more"
        return f"工具 {tool_name} 在可用服务器中未找到。MCP诊断: {details}"

    @staticmethod
    def _sanitize_error_message(message: str) -> str:
        message = re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[redacted]", message)
        message = re.sub(r"(sk-[A-Za-z0-9_-]{8,})", "[redacted]", message)
        return message
