#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
作者: [weego/WXAI-Team]
最后更新: 2026-02-20
"""

import asyncio
import functools
import json
import importlib
import importlib.util
import inspect
import math
import os
import re
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import List, Dict, Any, Callable, Union, Generator, AsyncGenerator, Optional

from .errors import format_error_code, format_aegis_agent_error
from .builtin_tools.python_executor import UNSAFE_PYTHON_TOOL_REASON, is_unsafe_python_tool
from .idempotency import (
    DEFAULT_SESSION_ID,
    IDEMPOTENCY_KEY_VERSION,
    IdempotencyKeyError,
    IdempotencyOutcome,
    IdempotencyStore,
    IdempotencyUnknownError,
    InMemoryIdempotencyStore,
    build_idempotency_key,
)
from .security import ApprovalToken, DEFAULT_TOOL_VERSION, SecurityContext
from .resources import run_async_resource


_TOOL_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SUPPORTED_TOOL_PARAM_TYPES = {"string", "integer", "number", "boolean", "array", "object"}

SIDE_EFFECT_READ_ONLY = "read_only"
SIDE_EFFECT_WRITE = "write"
SIDE_EFFECT_EXTERNAL = "external"
SIDE_EFFECT_UNKNOWN = "unknown"
SIDE_EFFECTS = frozenset({
    SIDE_EFFECT_READ_ONLY,
    SIDE_EFFECT_WRITE,
    SIDE_EFFECT_EXTERNAL,
    SIDE_EFFECT_UNKNOWN,
})
VALID_SIDE_EFFECTS = SIDE_EFFECTS
DEFAULT_SIDE_EFFECT = SIDE_EFFECT_UNKNOWN

# Task-local dispatch metadata consumed by the base approval boundary.  This
# keeps the stage-1 ``_authorize_side_effect`` hook signature intact while
# letting the base implementation verify the bound H2 idempotency key, tool
# version, and optional verification-only approval view.
_APPROVAL_DISPATCH_CONTEXT: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "aegis_agent_approval_dispatch_context", default=None
)

# Per-run approval runtime installed by the service runner (via
# ``approval_runtime_context``): an approval hook and the trusted security
# context used when an approval-required tool has no token.  Keeping this in a
# ContextVar lets an injected hook/context survive dispatcher rebuilds (e.g.
# runtime tool registration recreates AsyncToolDispatcher from core).
_APPROVAL_RUNTIME_CONTEXT: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "aegis_agent_approval_runtime_context", default=None
)


@contextmanager
def approval_runtime_context(
        *,
        hook: Any = None,
        security_context: Any = None,
):
    """Bind a per-run approval hook/security context for tool dispatches."""

    token = _APPROVAL_RUNTIME_CONTEXT.set(
        {"hook": hook, "security_context": security_context}
    )
    try:
        yield
    finally:
        _APPROVAL_RUNTIME_CONTEXT.reset(token)


def normalize_side_effect(value: Any) -> str:
    """Normalize a side_effect classification; missing/invalid values are unknown."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in SIDE_EFFECTS:
            return normalized
    return SIDE_EFFECT_UNKNOWN


def get_tool_side_effect(tool_info: Any) -> str:
    """Return the declared side_effect, defaulting unannotated tools to unknown."""
    if not isinstance(tool_info, Mapping):
        return SIDE_EFFECT_UNKNOWN
    return normalize_side_effect(tool_info.get("side_effect", SIDE_EFFECT_UNKNOWN))

_FENCED_JSON_BLOCK = re.compile(
    r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE
)


def _selected_tool_names(payload: Any) -> frozenset[str]:
    if not isinstance(payload, dict):
        raise ValueError("Tool selection must be a JSON object")
    tools = payload.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("Tool selection 'tools' must be a list")
    if any(not isinstance(tool, dict) or not isinstance(tool.get("name"), str) for tool in tools):
        raise ValueError("Each selected tool must have a string name")
    return frozenset(tool["name"].strip().lower() for tool in tools)


def _extract_json_payload(text: str) -> str:
    """Preserve complete JSON, otherwise extract an unambiguous tool selection."""
    content = text.strip()
    if not content:
        return content

    try:
        json.loads(content)
    except json.JSONDecodeError:
        pass
    else:
        return content

    candidates = []

    def add_candidate(candidate, payload):
        if isinstance(payload, dict) and "tools" in payload:
            candidates.append((candidate, _selected_tool_names(payload)))

    for fenced in _FENCED_JSON_BLOCK.finditer(content):
        candidate = fenced.group(1).strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        add_candidate(candidate, parsed)

    # raw_decode respects nested objects, quoted braces, and escapes. Skip the
    # complete decoded object rather than interpreting its children as choices.
    decoder = json.JSONDecoder()
    position = 0
    while (position := content.find("{", position)) >= 0:
        try:
            parsed, end = decoder.raw_decode(content, position)
        except json.JSONDecodeError:
            position += 1
            continue
        add_candidate(content[position:end], parsed)
        position = end

    if not candidates:
        return content
    if any(names != candidates[0][1] for _, names in candidates[1:]):
        raise ValueError("Conflicting tool selections in model output")
    return candidates[0][0]



class ToolRegistry:
    """集中管理工具注册表，避免全局变量"""

    def __init__(self):
        self._snapshot = ({}, {}, [])
        self._registration_counts: Dict[str, int] = {}

    @property
    def function_mappings(self):
        return self._snapshot[0]

    @function_mappings.setter
    def function_mappings(self, value):
        self._snapshot = (value, self._snapshot[1], self._snapshot[2])

    @property
    def function_info(self):
        return self._snapshot[1]

    @function_info.setter
    def function_info(self, value):
        self._snapshot = (self._snapshot[0], value, self._snapshot[2])

    @property
    def openai_function_schemas(self):
        return self._snapshot[2]

    @openai_function_schemas.setter
    def openai_function_schemas(self, value):
        self._snapshot = (self._snapshot[0], self._snapshot[1], value)

    def replace_snapshot(self, mappings, info, schemas):
        """Publish one fully validated MCP registry generation atomically."""
        self._snapshot = (mappings, info, schemas)

    def register_tool(self, func: Callable) -> bool:
        """注册单个工具"""
        if not hasattr(func, "tool_info"):
            return False

        tool_info = dict(func.tool_info)
        tool_name = tool_info["tool_name"]
        # Backward compatibility: existing tool_info definitions default to unknown.
        if tool_info.get("side_effect") is None:
            tool_info["side_effect"] = SIDE_EFFECT_UNKNOWN
        existing_func = self.function_mappings.get(tool_name)
        if tool_name not in self._registration_counts:
            self._registration_counts[tool_name] = 1
        elif existing_func is not func:
            self._registration_counts[tool_name] += 1

        # 注册到字典
        self.function_info[tool_name] = tool_info
        self.function_mappings[tool_name] = func

        # 构建 OpenAI 格式的工具描述
        tool_params_openai = {}
        tool_required = []
        for param in tool_info["tool_params"]:
            param_def = {k: v for k, v in param.items() if k not in ("name", "required")}
            tool_params_openai[param["name"]] = param_def
            if param.get("required", False):
                tool_required.append(param["name"])

        tool_def_openai = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_info["tool_description"],
                "parameters": {
                    "type": "object",
                    "properties": tool_params_openai,
                    "required": tool_required,
                },
            }
        }

        self.openai_function_schemas = [
            schema for schema in self.openai_function_schemas
            if schema.get("function", {}).get("name") != tool_name
        ]
        self.openai_function_schemas.append(tool_def_openai)
        return True

    def register_tools(self, tools: List[Callable]) -> bool:
        """批量注册工具"""
        success = True
        for func in tools:
            if not self.register_tool(func):
                success = False
        return success

    @staticmethod
    def validate_tool_info(tool_info: Any) -> List[Dict[str, str]]:
        """Return structured diagnostics for one ``tool_info`` definition."""
        diagnostics: List[Dict[str, str]] = []

        if not isinstance(tool_info, dict):
            return [{
                "tool": "<unknown>",
                "level": "error",
                "field": "tool_info",
                "message": "tool_info must be a dictionary",
            }]

        raw_tool_name = tool_info.get("tool_name")
        tool_name = raw_tool_name if isinstance(raw_tool_name, str) and raw_tool_name else "<unknown>"

        def add(level: str, field: str, message: str) -> None:
            diagnostics.append({
                "tool": tool_name,
                "level": level,
                "field": field,
                "message": message,
            })

        if not isinstance(raw_tool_name, str) or not raw_tool_name.strip():
            add("error", "tool_name", "tool_name must be a non-empty string")
        elif not _TOOL_NAME_PATTERN.fullmatch(raw_tool_name):
            add("error", "tool_name", "tool_name must match [A-Za-z_][A-Za-z0-9_]*")

        description = tool_info.get("tool_description")
        if not isinstance(description, str) or not description.strip():
            add("warning", "tool_description", "tool_description should not be empty")

        side_effect = tool_info.get("side_effect")
        if side_effect is not None:
            if not isinstance(side_effect, str) or side_effect.strip().lower() not in SIDE_EFFECTS:
                allowed = ", ".join(sorted(SIDE_EFFECTS))
                add("error", "side_effect", f"side_effect must be one of: {allowed}")

        params = tool_info.get("tool_params")
        if not isinstance(params, list):
            add("error", "tool_params", "tool_params must be a list")
            return diagnostics

        param_names: set[str] = set()
        for index, param in enumerate(params):
            field_prefix = f"tool_params[{index}]"
            if not isinstance(param, dict):
                add("error", field_prefix, "tool parameter must be a dictionary")
                continue

            param_name = param.get("name")
            if not isinstance(param_name, str) or not param_name.strip():
                add("error", f"{field_prefix}.name", "parameter name must be a non-empty string")
            elif param_name in param_names:
                add("error", f"{field_prefix}.name", f"duplicate parameter name `{param_name}`")
            else:
                param_names.add(param_name)

            param_type = param.get("type")
            if not isinstance(param_type, str) or param_type not in _SUPPORTED_TOOL_PARAM_TYPES:
                supported = ", ".join(sorted(_SUPPORTED_TOOL_PARAM_TYPES))
                add("error", f"{field_prefix}.type", f"parameter type must be one of: {supported}")

            param_description = param.get("description")
            if not isinstance(param_description, str) or not param_description.strip():
                add("warning", f"{field_prefix}.description", "parameter description should not be empty")

            if "required" in param and not isinstance(param["required"], bool):
                add("error", f"{field_prefix}.required", "required must be a boolean")

        return diagnostics

    def validate_tools(self) -> List[Dict[str, str]]:
        """Validate all registered tools without changing registration behavior."""
        diagnostics: List[Dict[str, str]] = []
        for tool_name, tool_info in self.function_info.items():
            diagnostics.extend(self.validate_tool_info(tool_info))
            count = self._registration_counts.get(tool_name, 0)
            if count > 1:
                diagnostics.append({
                    "tool": tool_name,
                    "level": "error",
                    "field": "tool_name",
                    "message": f"tool name `{tool_name}` was registered {count} times",
                })
        return diagnostics

    def get_tools(self) -> List[Dict[str, Any]]:
        """获取所有工具的描述（OpenAI 格式）"""
        return deepcopy(self.openai_function_schemas)

    def get_tools_str(self) -> str:
        """将工具描述转换为格式化的 JSON 字符串"""
        return json.dumps(self.openai_function_schemas, indent=4, ensure_ascii=False)

    def filter_tools(self, tool_reflection_result: str) -> List[Dict]:
        """根据内容过滤工具"""
        try:
            # 安全解析可能包含 Markdown 代码块的 JSON
            refined_content = _extract_json_payload(tool_reflection_result)

            parsed_data = json.loads(refined_content)
            valid_tools = _selected_tool_names(parsed_data)

            return [
                schema for schema in self.openai_function_schemas
                if isinstance(schema, dict) and
                   schema.get("function", {}).get("name", "").strip().lower() in valid_tools
            ]
        except (ValueError, TypeError, AttributeError) as e:
            raise ValueError(f"工具过滤失败: {str(e)}") from e


class ToolLoader:
    """工具加载器，支持动态加载和缓存"""

    def __init__(self, tools_directory: str = "tools"):
        self.tools_directory = tools_directory
        self.loaded_tools = {}

    def load_tool(self, tool_name: str) -> Callable:
        """加载单个工具"""
        if not self._is_safe_tool_name(tool_name):
            raise ValueError(f"Invalid tool name: {tool_name}")

        if tool_name in self.loaded_tools:
            return self.loaded_tools[tool_name]

        tools_directory = os.path.abspath(self.tools_directory)
        tool_path = os.path.abspath(os.path.join(tools_directory, f"{tool_name}.py"))
        if not tool_path.startswith(tools_directory + os.sep):
            raise ValueError(f"Tool path escapes tools directory: {tool_name}")
        if not os.path.exists(tool_path):
            raise FileNotFoundError(f"Tool '{tool_name}' not found in {tool_path}")

        # 动态加载模块
        spec = importlib.util.spec_from_file_location(tool_name, tool_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # 获取工具函数
        if hasattr(module, tool_name):
            tool_func = getattr(module, tool_name)
            if callable(tool_func) and hasattr(tool_func, "tool_info"):
                self.loaded_tools[tool_name] = tool_func
                return tool_func

        raise AttributeError(f"Tool '{tool_name}' is not properly defined in {tool_path}")

    @staticmethod
    def _is_safe_tool_name(tool_name: str) -> bool:
        return bool(_TOOL_NAME_PATTERN.fullmatch(str(tool_name)))

    def load_tools(self, tool_names: List[str]) -> Dict[str, Callable]:
        """批量加载工具"""
        for tool_name in tool_names:
            if tool_name not in self.loaded_tools:
                self.load_tool(tool_name)
        return self.loaded_tools


class AsyncToolDispatcher:
    """异步工具调度器"""

    def __init__(
        self,
        function_mappings: Dict[str, Callable] = None,
        function_info: Dict[str, Dict[str, Any]] = None,
        idempotency_store: Optional[IdempotencyStore] = None,
        idempotency_version: str = IDEMPOTENCY_KEY_VERSION,
        capability_gate: Any = None,
        security_context: Any = None,
        approval_service: Any = None,
        approval_verifier: Any = None,
        ledger: Any = None,
        retry_policy: Any = None,
        retry_clock: Optional[Callable[[], float]] = None,
        retry_sleep: Optional[Callable[[float], Any]] = None,
        retry_random_value: Any = None,
        approval_hook: Any = None,
    ):
        self.function_mappings = function_mappings or {}
        self.function_info = function_info or {}
        if approval_hook is not None and not callable(approval_hook):
            raise TypeError("approval_hook must be callable or None")
        # Optional per-run approval requester.  It is consulted only when a
        # non-read-only tool needs approval and no approval token was provided;
        # returning an ApprovalToken (or mapping) lets the normal H3
        # verification/consumption boundary proceed, raising fails closed.
        self.approval_hook = approval_hook
        # Any IdempotencyStore implementation may be injected; this includes
        # the durable persistent.ControlStoreIdempotencyStore.
        self.idempotency_store: IdempotencyStore = (
            idempotency_store if idempotency_store is not None else InMemoryIdempotencyStore()
        )
        self.idempotency_version = idempotency_version
        # Optional CapabilityGate/SecurityContext used for permission checks
        # before the side-effect approval boundary. Permission checks can also
        # be supplied per dispatch call.
        self.capability_gate = capability_gate
        self.security_context = security_context
        # Approval verification is intentionally separate from issuance: a
        # dispatcher may receive an ApprovalService (from which it derives a
        # verification-only view) or an ApprovalVerifier that has no issue API.
        self.approval_service = approval_service
        resolved_verifier = approval_verifier
        if resolved_verifier is None and approval_service is not None:
            resolved_verifier = self._coerce_verifier(approval_service)
        self.approval_verifier = resolved_verifier
        # Optional minimal side-effect ledger (persistent.ledger.MinimalLedger).
        # When supplied, non-read-only executions reserve before the tool runs
        # and settle/release/freeze according to the execution outcome.
        self.ledger = ledger
        # H4 retry policy (persistent.retries.RetryPolicy).  ``None`` keeps the
        # pre-H4 single-attempt semantics exactly unchanged.  When configured,
        # only read-only tools or failures explicitly declared safe-to-repeat
        # are retried; side-effecting tools never auto-retry after execution.
        if retry_policy is not None and not callable(getattr(retry_policy, "delay", None)):
            raise TypeError("retry_policy must provide delay(exc, retry_number)")
        self.retry_policy = retry_policy
        self.retry_clock = retry_clock or time.monotonic
        self.retry_sleep = retry_sleep
        self.retry_random_value = retry_random_value

    @staticmethod
    def _coerce_verifier(candidate: Any) -> Any:
        verifier = getattr(candidate, "verifier", None)
        if callable(verifier):
            return verifier()
        return candidate

    def _build_idempotency_key(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> str:
        effective_session_id = DEFAULT_SESSION_ID if session_id is None else session_id
        return build_idempotency_key(
            version=self.idempotency_version,
            session_id=effective_session_id,
            tool_name=tool_name,
            params=tool_params,
        )

    async def dispatch(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        timeout: Optional[float] = None,
        approval_token: Any = None,
        security_context: Any = None,
        capability_gate: Any = None,
        context: Any = None,
        approval_verifier: Any = None,
        approval_service: Any = None,
        retry_deadline: Optional[float] = None,
    ) -> Union[str, Generator[str, None, None]]:
        """调用工具执行，支持同步/异步工具及流式输出。

        异步生成器工具的结果在 dispatch 内收集并序列化为 str 返回；
        只读同步生成器工具在未指定 timeout 时透传 Generator，由调用方逐块
        消费以支持只读流式输出；显式指定 timeout 时在调用前以 LA-TOOL 拒绝
        （同步生成器无法兑现显式超时，不会执行任何生成器代码）；
        非只读同步生成器工具在审批、幂等占位和账本预留之前被明确拒绝并返回
        LA-TOOL 错误，不会执行任何生成器代码。

        幂等语义（H2）：
        - 幂等键 = 版本号 + 会话ID + 工具名 + 规范化参数哈希；
        - 同键的并发调用只有一个真正执行，其余等待同一结果；
        - 终态结果（包括工具异常格式化后的错误串）会被缓存，重复调用不再执行工具；
        - ``session_id`` 为可选关键字参数，缺省时使用
          ``idempotency.DEFAULT_SESSION_ID``：所有不传 session_id 的调用共用同一个
          默认会话作用域。需要隔离不同会话时必须显式传入不同的 session_id。
        - 同步生成器工具返回一次性 Generator，无法被 H2 幂等占位、Ledger 和 timeout
          安全包裹：只读同步生成器无副作用，未指定 timeout 时仍透传执行（不做幂等
          缓存）；显式指定 timeout 时因无法兑现超时而在调用前以 LA-TOOL 拒绝且不
          执行；非只读（``write``/``external``/``unknown``）同步生成器会被明确拒绝
          且不执行，需改用异步生成器或普通可调用工具。
        - ``timeout`` 为可选执行超时（秒）。同步普通函数工具通过
          ``loop.run_in_executor`` 在线程池中执行，``asyncio.wait_for`` 超时时只
          取消对结果的等待，**不会也不能杀死工作线程**：超时后线程仍可能继续运行
          并最终完成副作用，因此不得宣称执行已被取消。超时、工具抛出
          TimeoutError 或进程级中断会调用 ``store.mark_unknown`` 记录 unknown
          状态，该键不会被重跑，再次调用会抛出
          :class:`IdempotencyUnknownError`，直到宿主/程序通过 :meth:`reconcile`
          将其裁定为 completed 或 failed。
        - H3 副作用边界（阶段2）：``tool_info["side_effect"]`` 缺省为 ``unknown``；
          仅显式声明 ``read_only`` 的工具无需审批放行，``write``/``external``/
          ``unknown`` 必须携带与当前主体、工具名+版本、规范化参数哈希、H2 幂等键、
          有效期匹配的一次性有效 ApprovalToken 才执行。

        审批与幂等顺序：
        - 权限判断先于审批与幂等占位；越权在审批消费前以 ``LA-POLICY`` 拒绝。
        - 已终态/未知的 H2 幂等键先返回原结果/原错误（不消费 token）。
        - 幂等占位先于审批消费：先原子抢占 H2 pending 占位，仅占位 owner 才请求
          ``approval_hook`` 并校验/消费一次性 token；等待者不调用 hook，也不消费
          token。同 token 并发仅一个成功，其余在占位解析后以 ``LA-APPROVAL`` 拒绝；
          持不同 token 的等待者返回同一结果且其 token 保持未消费。owner 在审批
          等待/消费阶段被取消会释放 pending 占位（若 token 已消费则保持已消费，
          重试需新 token）；消费后超时/崩溃进入 unknown 对账且不会自动重跑。
        - 提供 ``security_context`` 时经 CapabilityGate 做权限判断，审批不会扩大权限。
        - H3 副作用账本（阶段3）：注入 ``ledger`` 后，非只读工具在真正执行前
          按 H2 幂等键 ``reserve``；成功 ``settle``，工具明确抛错 ``release``；
          超时/中断/取消等 unknown 结果 ``freeze``（不释放），随后由
          :meth:`reconcile` 按裁定结果转为 ``settle`` 或 ``release``。
          ``release``/``settle``/``freeze`` 写入失败不会让 H2 预留停留 pending：
          幂等键转为 ``unknown``（可对账），由 :meth:`reconcile` 收敛 Ledger 与
          H2 状态；未知期间不会自动重跑工具，副作用不重复。
        - H4 重试接入（阶段2）：仅当构造时注入 ``retry_policy`` 才启用有界重试；
          只读工具的瞬态失败，或工具显式抛出 ``BackendFailure(safe_to_retry=True)``
          表明本次未执行的瞬态失败，按策略退避重试。重试发生在同一幂等键和
          同一审批/Ledger 预留内，不会重复消费 ApprovalToken 或重复结算 Ledger。
          ``write``/``external``/``unknown`` 执行后的瞬态失败不自动重试，进入
          unknown 对账。``retry_deadline``（可选，与注入 ``retry_clock`` 同源的
          绝对时间戳）会阻止跨越 deadline 的休眠或重试。未配置 ``retry_policy``
          时仅关闭自动重试，不改变 H2/H3 的语义（副作用工具执行后的瞬态失败
          仍进入 unknown 对账）。
        """
        if security_context is None:
            security_context = context
        if retry_deadline is not None:
            if (
                isinstance(retry_deadline, bool)
                or not isinstance(retry_deadline, (int, float))
                or not math.isfinite(retry_deadline)
            ):
                raise ValueError("retry_deadline must be a finite timestamp or None")
        if timeout is not None:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError("timeout must be a positive finite number or None")

        if tool_name not in self.function_mappings:
            return format_error_code("LA-TOOL", f"Tool `{tool_name}` not found.")

        tool_call = self.function_mappings[tool_name]
        if is_unsafe_python_tool(tool_name, tool_call):
            return format_error_code("LA-SANDBOX", UNSAFE_PYTHON_TOOL_REASON)
        validation_error = self._validate_tool_params(tool_name, tool_params)
        if validation_error:
            return validation_error

        side_effect = self._resolve_tool_side_effect(tool_name, tool_call)
        approval_required = side_effect != SIDE_EFFECT_READ_ONLY
        runtime_approval = _APPROVAL_RUNTIME_CONTEXT.get() or {}
        effective_context = (
            security_context if security_context is not None else self.security_context
        )
        if effective_context is None:
            effective_context = runtime_approval.get("security_context")
        approval_hook = (
            self.approval_hook
            if self.approval_hook is not None
            else runtime_approval.get("hook")
        )
        # Permission/policy checks always precede approval consumption and
        # idempotency reservation. A denied caller never consumes a token and
        # never pollutes the idempotency store.
        permission_error = await self._authorize_tool_permissions(
            tool_name,
            side_effect,
            tool_params,
            security_context=effective_context,
            capability_gate=capability_gate,
        )
        if permission_error:
            return permission_error

        try:
            idempotency_key = self._build_idempotency_key(
                tool_name, tool_params, session_id
            )
        except IdempotencyKeyError as e:
            return format_error_code(
                "LA-TOOL", f"Idempotency key canonicalization failed: {e}"
            )

        tool_version = self._resolve_tool_version(tool_name, tool_call)
        effective_verifier = self._resolve_approval_verifier(
            approval_verifier, approval_service
        )
        approval_context = {
            "idempotency_key": idempotency_key,
            "tool_version": tool_version,
            "approval_verifier": effective_verifier,
        }

        if inspect.isgeneratorfunction(tool_call):
            # 同步生成器返回一次性 Generator，dispatch 无法安全地在流式迭代
            # 外包住 H2 幂等占位 / Ledger reserve→settle/freeze / timeout，
            # 也无法缓存终态结果。非只读工具若放行会在审批后被直接执行并绕过
            # 这些安全边界，因此在审批与占位之前明确拒绝，并返回清晰错误。
            # 只读同步生成器无副作用，不需要审批和账本预留，保留逐块透传以
            # 兼容既有只读流式工具（仅不做 H2 幂等缓存）。但显式 timeout 无法
            # 安全包裹一次性 Generator，故在调用前明确拒绝且不执行生成器代码。
            if approval_required:
                return format_error_code(
                    "LA-TOOL",
                    f"Tool `{tool_name}` is a synchronous generator with "
                    f"side_effect `{side_effect}`; non-read-only synchronous "
                    "generator tools are rejected because streaming would "
                    "bypass H2 idempotency, the side-effect ledger, and timeout "
                    "controls. Convert it to an async generator or a "
                    "non-generator callable (only read_only synchronous "
                    "generators may stream through dispatch).",
                )
            if timeout is not None:
                return format_error_code(
                    "LA-TOOL",
                    f"Tool `{tool_name}` is a read_only synchronous generator; "
                    "synchronous generator tools cannot honour an explicit "
                    "timeout and were not executed. Use an async generator or "
                    "a non-generator callable, or call it without timeout.",
                )
            try:
                return tool_call(**tool_params)
            except Exception as e:
                return self._format_tool_exception(e)

        store = self.idempotency_store
        lookup = await self._lookup_idempotency_outcome(store, idempotency_key)

        if lookup is None:
            # A custom IdempotencyStore without a non-mutating lookup: reserve
            # first so terminal H2 results are still returned without token
            # validation/consumption, and only the reservation owner requests
            # approval / consumes a token.
            outcome = await store.get_or_reserve(idempotency_key)
            if not outcome.owner:
                return self._resolve_non_owner_outcome(
                    tool_name,
                    side_effect,
                    idempotency_key,
                    outcome,
                    approval_required=approval_required,
                    approval_token=approval_token,
                )
            if approval_required:
                boundary_error = await self._authorize_owner_before_execution(
                    store,
                    tool_name,
                    side_effect,
                    tool_params,
                    idempotency_key,
                    approval_token=approval_token,
                    security_context=effective_context,
                    capability_gate=capability_gate,
                    approval_context=approval_context,
                    session_id=session_id,
                    approval_hook=approval_hook,
                )
                if boundary_error:
                    return boundary_error
            return await self._execute_as_owner(
                tool_name,
                tool_params,
                idempotency_key,
                timeout=timeout,
                approval_required=approval_required,
                side_effect=side_effect,
                retry_deadline=retry_deadline,
            )

        status, outcome = lookup
        if status in ("completed", "failed", "unknown"):
            # H2 terminal/unknown hit: return the original state first without
            # validating or consuming the supplied token.
            return self._resolve_idempotency_outcome(idempotency_key, outcome)

        if status == "pending":
            # Another execution owns this key. For approval-required tools,
            # validate the token without consuming it so a concurrent replay
            # of the same (already consumed) token is rejected, while a fresh
            # valid token waits for the in-flight result untouched.
            if approval_required:
                pre_error = self._prevalidate_approval(
                    tool_name,
                    side_effect,
                    tool_params,
                    security_context=effective_context,
                    approval_token=approval_token,
                    approval_context=approval_context,
                )
                if pre_error:
                    return pre_error
            outcome = await store.get_or_reserve(idempotency_key)
            if not outcome.owner:
                return self._resolve_non_owner_outcome(
                    tool_name,
                    side_effect,
                    idempotency_key,
                    outcome,
                    approval_required=approval_required,
                    approval_token=approval_token,
                )
            # Reservation became ours (e.g. a previous pending entry was
            # released between the peek and this reserve): authorize and
            # consume the approval token now.
            if approval_required:
                boundary_error = await self._authorize_owner_before_execution(
                    store,
                    tool_name,
                    side_effect,
                    tool_params,
                    idempotency_key,
                    approval_token=approval_token,
                    security_context=effective_context,
                    capability_gate=capability_gate,
                    approval_context=approval_context,
                    session_id=session_id,
                    approval_hook=approval_hook,
                )
                if boundary_error:
                    return boundary_error
            return await self._execute_as_owner(
                tool_name,
                tool_params,
                idempotency_key,
                timeout=timeout,
                approval_required=approval_required,
                side_effect=side_effect,
                retry_deadline=retry_deadline,
            )

        # No H2 entry exists yet. Reserve first so only the reservation owner
        # requests the approval hook / consumes a token; waiters resolve the
        # shared outcome without consuming their own token.
        outcome = await store.get_or_reserve(idempotency_key)
        if not outcome.owner:
            return self._resolve_non_owner_outcome(
                tool_name,
                side_effect,
                idempotency_key,
                outcome,
                approval_required=approval_required,
                approval_token=approval_token,
            )
        if approval_required:
            boundary_error = await self._authorize_owner_before_execution(
                store,
                tool_name,
                side_effect,
                tool_params,
                idempotency_key,
                approval_token=approval_token,
                security_context=effective_context,
                capability_gate=capability_gate,
                approval_context=approval_context,
                session_id=session_id,
                approval_hook=approval_hook,
            )
            if boundary_error:
                return boundary_error
        return await self._execute_as_owner(
            tool_name,
            tool_params,
            idempotency_key,
            timeout=timeout,
            approval_required=approval_required,
            side_effect=side_effect,
            retry_deadline=retry_deadline,
        )

    async def _request_approval_via_hook(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        approval_token: Any,
        security_context: Any,
        approval_context: Dict[str, Any],
        session_id: Optional[str],
        approval_hook: Any,
    ) -> Any:
        """Ask an injected approval hook for a token when none was supplied.

        The hook is only consulted for approval-required calls without a token;
        read-only tools, cached H2 results, waiters that do not own the pending
        reservation and calls that already carry a token never invoke it.
        Returning ``None`` leaves the existing LA-APPROVAL rejection untouched;
        raising propagates (fail closed) before any token consumption or tool
        execution, and the owner's pending reservation is released best-effort.
        """
        if approval_token is not None or approval_hook is None:
            return approval_token
        result = approval_hook(
            tool_name=tool_name,
            tool_params=tool_params,
            side_effect=side_effect,
            idempotency_key=approval_context.get("idempotency_key"),
            tool_version=approval_context.get("tool_version"),
            session_id=session_id,
            security_context=security_context,
        )
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return None
        if isinstance(result, ApprovalToken):
            return result
        if isinstance(result, Mapping):
            return ApprovalToken.from_dict(result)
        raise TypeError(
            "approval_hook must return an ApprovalToken, a mapping or None"
        )

    async def _execute_as_owner(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        idempotency_key: str,
        *,
        timeout: Optional[float],
        approval_required: bool,
        side_effect: str = SIDE_EFFECT_UNKNOWN,
        retry_deadline: Optional[float] = None,
    ) -> str:
        store = self.idempotency_store
        ledger = self.ledger
        ledger_reserved = False
        if ledger is not None and approval_required:
            try:
                # Reserve the side-effect hold before execution. Rejection is
                # fail-closed: release the H2 pending reservation so no waiter
                # is left blocked and do not run the tool.
                ledger.reserve(idempotency_key)
            except BaseException:
                await self._release_idempotency_reservation(
                    store,
                    idempotency_key,
                    reason=(
                        f"tool `{tool_name}` ledger reserve failed before "
                        "execution; pending reservation release failed"
                    ),
                )
                raise
            ledger_reserved = True
        try:
            result = await self._execute_with_retry(
                tool_name,
                tool_params,
                side_effect=side_effect,
                timeout=timeout,
                retry_deadline=retry_deadline,
            )
        except asyncio.CancelledError:
            if approval_required:
                # The token was already consumed; treat interruption as an
                # unknown side-effect outcome and do not rerun automatically.
                reason = (
                    f"tool `{tool_name}` was cancelled after approval consumption; "
                    "outcome is unknown"
                )
                if ledger_reserved:
                    self._freeze_ledger_reservation(ledger, idempotency_key, reason)
                try:
                    await store.mark_unknown(idempotency_key, reason)
                except BaseException:
                    pass
                raise
            # 调用方显式取消（无需审批的只读路径）：释放占位，允许后续重新执行；
            # 若释放写入失败则转 unknown 以便后续对账收敛。
            await self._release_idempotency_reservation(
                store,
                idempotency_key,
                reason=(
                    f"tool `{tool_name}` was cancelled but pending "
                    "reservation release failed"
                ),
            )
            raise
        except (TimeoutError, asyncio.TimeoutError) as e:
            # 超时后无法确认工具是否已产生副作用，记录 unknown 等待对账。
            detail = str(e) or "execution timed out"
            reason = f"tool `{tool_name}` timed out: {detail}"
            if ledger_reserved:
                self._freeze_ledger_reservation(ledger, idempotency_key, reason)
            await store.mark_unknown(idempotency_key, reason)
            raise IdempotencyUnknownError(idempotency_key, reason) from e
        except Exception as e:
            if self._should_mark_unknown_after_transient_failure(side_effect, e) or getattr(e, 'outcome', None) == 'unknown':
                # A transient failure from a side-effecting tool may have
                # happened after effects were applied. Never auto-retry it;
                # freeze the reservation and require explicit reconciliation.
                reason = (
                    f"tool `{tool_name}` failed transiently after execution; "
                    f"outcome is unknown: {e}"
                )
                if ledger_reserved:
                    self._freeze_ledger_reservation(ledger, idempotency_key, reason)
                await store.mark_unknown(idempotency_key, reason)
                raise IdempotencyUnknownError(idempotency_key, reason) from e
            # 工具明确抛错：保持 H2 缓存格式化错误串的既有语义，但副作用
            # 账本视为明确失败并释放预留（不重复结算）。
            formatted = self._format_tool_exception(e)
            if ledger_reserved:
                try:
                    ledger.release(idempotency_key)
                except BaseException as ledger_error:
                    # release 写入失败不能把 H2 预留留在 pending：转为
                    # unknown，等待 reconcile 裁定（未执行 -> failed/released）。
                    reason = (
                        f"tool `{tool_name}` raised an explicit error but ledger "
                        f"release failed; outcome requires reconciliation: "
                        f"{type(ledger_error).__name__}: {ledger_error}"
                    )
                    try:
                        await store.mark_unknown(idempotency_key, reason)
                    except BaseException:
                        pass
                    raise
            await store.complete(idempotency_key, formatted)
            return formatted
        except BaseException as e:
            # 崩溃/进程级中断：结果未知，禁止自动重跑，落 unknown 等待对账。
            reason = f"tool `{tool_name}` interrupted: {type(e).__name__}: {e}"
            if ledger_reserved:
                self._freeze_ledger_reservation(ledger, idempotency_key, reason)
            try:
                await store.mark_unknown(idempotency_key, reason)
            except BaseException:
                pass
            raise
        if ledger_reserved:
            try:
                # 先结算 Ledger 再写 H2 终态：settle 写入失败时 H2 仍处于
                # pending，可转为 unknown 等待对账（已成功 -> completed/settled）。
                ledger.settle(idempotency_key)
            except BaseException as ledger_error:
                reason = (
                    f"tool `{tool_name}` succeeded but ledger settle failed; "
                    f"outcome requires reconciliation: "
                    f"{type(ledger_error).__name__}: {ledger_error}"
                )
                try:
                    await store.mark_unknown(idempotency_key, reason)
                except BaseException:
                    pass
                raise
        await store.complete(idempotency_key, result)
        return result

    async def _execute_with_retry(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        *,
        side_effect: str,
        timeout: Optional[float],
        retry_deadline: Optional[float],
    ) -> str:
        """Run the tool body with bounded H4 retries; default is one attempt."""
        policy = self.retry_policy
        attempt = 0
        while True:
            attempt += 1
            try:
                return await run_async_resource('tool',
                    lambda: self._invoke_tool(tool_name, tool_params), timeout=timeout)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if policy is None:
                    raise
                failure, retry_allowed = self._classify_tool_retry_failure(
                    exc, side_effect
                )
                if not retry_allowed:
                    raise
                delay = policy.delay(
                    failure, attempt, random_value=self.retry_random_value
                )
                if delay is None:
                    raise
                if retry_deadline is not None:
                    now = self.retry_clock()
                    if now >= retry_deadline or now + delay > retry_deadline:
                        raise
                await self._wait_retry_delay(delay)

    @staticmethod
    def _classify_tool_retry_failure(exc: Exception, side_effect: str):
        from .persistent.retries import BackendFailure, classify_failure

        failure = classify_failure(exc)
        retryable = (
            failure.retryable
            and failure.safe_to_retry
            and failure.category in ("transient", "rate_limit", "unavailable")
        )
        if not retryable:
            return failure, False
        if side_effect == SIDE_EFFECT_READ_ONLY:
            return failure, True
        # Side-effecting tools are retried only when the tool explicitly
        # declares that the failed dispatch did not execute (an explicit
        # BackendFailure with safe_to_retry=True), never for a generic
        # connection error that may have happened after the side effect began.
        if isinstance(exc, BackendFailure) and exc.retryable and exc.safe_to_retry:
            return failure, True
        return failure, False

    def _should_mark_unknown_after_transient_failure(
        self, side_effect: str, exc: Exception
    ) -> bool:
        if side_effect == SIDE_EFFECT_READ_ONLY:
            return False
        from .persistent.retries import BackendFailure, classify_failure

        if isinstance(exc, BackendFailure) and exc.retryable and exc.safe_to_retry:
            # The tool explicitly reported the attempt did not execute.
            return False
        failure = classify_failure(exc)
        return (
            failure.retryable
            and failure.category in ("transient", "rate_limit", "unavailable")
        )

    async def _wait_retry_delay(self, delay: float) -> None:
        sleep = self.retry_sleep if self.retry_sleep is not None else asyncio.sleep
        result = sleep(delay)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _freeze_ledger_reservation(
        ledger: Any, idempotency_key: str, reason: Optional[str]
    ) -> None:
        try:
            ledger.freeze(idempotency_key, reason=reason)
        except Exception:
            # The unknown H2 outcome is authoritative; a ledger update failure
            # must not hide IdempotencyUnknownError or the original interruption.
            pass

    def _resolve_idempotency_outcome(
        self, idempotency_key: str, outcome: IdempotencyOutcome
    ) -> Any:
        if getattr(outcome, "unknown", False):
            if isinstance(outcome.error, IdempotencyUnknownError):
                raise outcome.error
            raise IdempotencyUnknownError(
                idempotency_key, str(outcome.error or "")
            )
        if outcome.error is not None:
            raise outcome.error
        return outcome.result

    def _resolve_non_owner_outcome(
        self,
        tool_name: str,
        side_effect: str,
        idempotency_key: str,
        outcome: IdempotencyOutcome,
        *,
        approval_required: bool,
        approval_token: Any,
    ) -> Any:
        """Resolve a non-owner reservation outcome without consuming a token.

        Waiters receive the owner's result/error unchanged, except that a
        caller which supplied the same token the owner already consumed is
        rejected with ``LA-APPROVAL`` (preserving same-token concurrent
        rejection semantics). A caller with a different, unconsumed token
        still gets the cached result and keeps its token unused.
        """
        result = self._resolve_idempotency_outcome(idempotency_key, outcome)
        if (
            approval_required
            and approval_token is not None
            and getattr(approval_token, "consumed_at", None) is not None
        ):
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires approval; "
                "the supplied approval token was already consumed by a concurrent call "
                "and the tool was not executed.",
            )
        return result

    async def _authorize_owner_before_execution(
        self,
        store: IdempotencyStore,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        idempotency_key: str,
        *,
        approval_token: Any,
        security_context: Any,
        capability_gate: Any,
        approval_context: Dict[str, Any],
        session_id: Optional[str],
        approval_hook: Any,
    ) -> Optional[str]:
        """Request hook token and authorize as the H2 pending reservation owner.

        Only the owner calls the approval hook and consumes the token. Any
        failure or cancellation before tool execution releases the pending
        reservation best-effort (or marks it unknown when release fails), so
        waiters are never left stuck and the tool never executes. If the token
        was already consumed before cancellation, releasing the reservation is
        still safe because the tool never ran; the consumed token stays
        consumed and a retry requires a fresh token.
        """
        try:
            approval_token = await self._request_approval_via_hook(
                tool_name,
                side_effect,
                tool_params,
                approval_token=approval_token,
                security_context=security_context,
                approval_context=approval_context,
                session_id=session_id,
                approval_hook=approval_hook,
            )
            boundary_error = await self._authorize_side_effect_with_context(
                tool_name,
                side_effect,
                tool_params,
                security_context=security_context,
                approval_token=approval_token,
                capability_gate=capability_gate,
                approval_context=approval_context,
            )
        except BaseException:
            await self._release_idempotency_reservation(
                store,
                idempotency_key,
                reason=(
                    f"tool `{tool_name}` was cancelled or interrupted before "
                    "execution; pending reservation release failed"
                ),
            )
            raise
        if boundary_error:
            await self._release_idempotency_reservation(
                store,
                idempotency_key,
                reason=(
                    f"tool `{tool_name}` failed approval before execution; "
                    "pending reservation release failed"
                ),
            )
        return boundary_error

    async def _release_idempotency_reservation(
        self,
        store: IdempotencyStore,
        key: str,
        *,
        reason: Optional[str] = None,
    ) -> None:
        try:
            await store.release(key)
        except BaseException:
            # Releasing the pending reservation failed; move it to unknown so a
            # later reconcile can converge it instead of staying pending.
            try:
                await store.mark_unknown(
                    key,
                    reason
                    or "pending idempotency reservation could not be released",
                )
            except BaseException:
                pass

    async def _lookup_idempotency_outcome(
        self, store: IdempotencyStore, key: str
    ) -> Optional[tuple[str, Optional[IdempotencyOutcome]]]:
        """Return a non-mutating snapshot of an idempotency key, if supported.

        Known stores expose either ``peek`` (durable store) or the in-memory
        ``_entries``/``_lock`` pair. For custom stores without a read-only
        lookup, ``None`` signals the caller to use the reserve-first fallback.
        """
        peek = getattr(store, "peek", None)
        if callable(peek):
            try:
                snapshot = peek(key)
                if inspect.isawaitable(snapshot):
                    snapshot = await snapshot
            except NotImplementedError:
                snapshot = None
            if snapshot is None:
                return ("missing", None)
            if isinstance(snapshot, tuple) and len(snapshot) == 2:
                status, outcome = snapshot
                return status, outcome
            if isinstance(snapshot, IdempotencyOutcome):
                if getattr(snapshot, "unknown", False):
                    return ("unknown", snapshot)
                if snapshot.error is not None:
                    return ("failed", snapshot)
                if snapshot.owner:
                    return ("pending", None)
                return ("completed", snapshot)
            return None
        entries = getattr(store, "_entries", None)
        lock = getattr(store, "_lock", None)
        if isinstance(entries, dict) and lock is not None:
            async with lock:
                entry = entries.get(key)
                if entry is None:
                    return ("missing", None)
                status = getattr(entry, "status", None)
                if status == "completed":
                    return (
                        "completed",
                        IdempotencyOutcome(owner=False, result=entry.result),
                    )
                if status == "failed":
                    return (
                        "failed",
                        IdempotencyOutcome(owner=False, error=entry.error),
                    )
                if status == "unknown":
                    reason = getattr(entry, "reason", "") or ""
                    return (
                        "unknown",
                        IdempotencyOutcome(
                            owner=False,
                            error=IdempotencyUnknownError(key, reason),
                            unknown=True,
                        ),
                    )
                if status == "pending":
                    return ("pending", None)
        return None

    def _resolve_approval_verifier(
        self, approval_verifier: Any, approval_service: Any
    ) -> Any:
        verifier = approval_verifier
        if verifier is None and approval_service is not None:
            verifier = self._coerce_verifier(approval_service)
        if verifier is None:
            verifier = self.approval_verifier
        return verifier

    def _resolve_tool_version(self, tool_name: str, tool_call: Callable) -> str:
        candidates = [self.function_info.get(tool_name), getattr(tool_call, "tool_info", None)]
        for info in candidates:
            if isinstance(info, Mapping):
                for key in ("tool_version", "version"):
                    value = info.get(key)
                    if value is not None and str(value).strip():
                        return str(value)
        for attr in ("tool_version", "version"):
            value = getattr(tool_call, attr, None)
            if value is not None and str(value).strip():
                return str(value)
        return DEFAULT_TOOL_VERSION

    async def _authorize_side_effect_with_context(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any,
        approval_token: Any,
        capability_gate: Any,
        approval_context: Dict[str, Any],
    ) -> Optional[str]:
        context_token = _APPROVAL_DISPATCH_CONTEXT.set(approval_context)
        try:
            return await self._authorize_side_effect(
                tool_name,
                side_effect,
                tool_params,
                security_context=security_context,
                approval_token=approval_token,
                capability_gate=capability_gate,
            )
        finally:
            _APPROVAL_DISPATCH_CONTEXT.reset(context_token)

    def _prevalidate_approval(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any,
        approval_token: Any,
        approval_context: Dict[str, Any],
    ) -> Optional[str]:
        return self._validate_approval_token(
            tool_name,
            side_effect,
            tool_params,
            security_context=security_context,
            approval_token=approval_token,
            approval_context=approval_context,
            consume=False,
        )

    async def _verify_and_consume_approval(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any,
        approval_token: Any,
        approval_context: Dict[str, Any],
    ) -> Optional[str]:
        pre_error = self._validate_approval_token(
            tool_name,
            side_effect,
            tool_params,
            security_context=security_context,
            approval_token=approval_token,
            approval_context=approval_context,
            consume=False,
        )
        if pre_error:
            return pre_error
        # Yield once before the atomic consume. This makes calls launched
        # together (e.g. asyncio.gather with a fast synchronous tool) all reach
        # the token boundary before the winner completes, so same-token
        # concurrent losers are rejected rather than observing an H2 hit.
        await asyncio.sleep(0)
        return self._validate_approval_token(
            tool_name,
            side_effect,
            tool_params,
            security_context=security_context,
            approval_token=approval_token,
            approval_context=approval_context,
            consume=True,
        )

    def _validate_approval_token(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any,
        approval_token: Any,
        approval_context: Dict[str, Any],
        consume: bool,
    ) -> Optional[str]:
        if side_effect == SIDE_EFFECT_READ_ONLY:
            return None
        if approval_token is None:
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires approval "
                "before execution; no approval token was provided and the tool was not executed.",
            )
        if not isinstance(approval_token, ApprovalToken):
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires approval; "
                "the provided approval token is not a valid ApprovalToken and the tool was not executed.",
            )
        if approval_token.reusable:
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires a single-use "
                "approval token; reusable tokens are not accepted and the tool was not executed.",
            )
        if not isinstance(security_context, SecurityContext):
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires approval; "
                "a trusted SecurityContext is required to verify the approval token and the tool was not executed.",
            )
        context_info = approval_context or {}
        verifier = context_info.get("approval_verifier")
        idempotency_key = context_info.get("idempotency_key")
        tool_version = context_info.get("tool_version") or self._resolve_tool_version(
            tool_name, self.function_mappings.get(tool_name)
        )
        try:
            approval_token.verify(
                tool_name,
                tool_params,
                security_context,
                resource=None,
                consume=consume,
                tool_name=tool_name,
                tool_version=tool_version,
                idempotency_key=idempotency_key,
                verifier=verifier,
            )
        except Exception as exc:
            return format_error_code(
                "LA-APPROVAL",
                f"Tool `{tool_name}` has side_effect `{side_effect}` and requires approval; "
                f"approval token was rejected: {exc}. The tool was not executed.",
            )
        return None

    def _resolve_tool_side_effect(self, tool_name: str, tool_call: Callable) -> str:
        """Resolve side_effect from function_info, falling back to func.tool_info."""
        tool_info = self.function_info.get(tool_name)
        if tool_info is None:
            tool_info = getattr(tool_call, "tool_info", None)
        return get_tool_side_effect(tool_info)

    def _build_tool_capability_spec(self, tool_name: str, side_effect: str) -> Any:
        from .capabilities import CapabilityRisk, CapabilitySpec

        risk = {
            SIDE_EFFECT_READ_ONLY: CapabilityRisk.READ_ONLY,
            SIDE_EFFECT_WRITE: CapabilityRisk.ISOLATED_WRITE,
            SIDE_EFFECT_EXTERNAL: CapabilityRisk.SENSITIVE,
            SIDE_EFFECT_UNKNOWN: CapabilityRisk.DESTRUCTIVE,
        }.get(side_effect, CapabilityRisk.DESTRUCTIVE)
        info = self.function_info.get(tool_name)
        description = str(info.get("tool_description", "")) if isinstance(info, Mapping) else ""
        return CapabilitySpec(
            name=f"tool.{tool_name}",
            description=description,
            risk=risk,
            read=side_effect == SIDE_EFFECT_READ_ONLY,
            write=side_effect == SIDE_EFFECT_WRITE,
            network=side_effect == SIDE_EFFECT_EXTERNAL,
            execute=True,
            cancellable=True,
            # Approval is enforced at the side-effect boundary after this
            # permission/policy check; approval never widens permissions.
            requires_approval=False,
            metadata={"tool_name": tool_name, "side_effect": side_effect},
        )

    async def _authorize_tool_permissions(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any = None,
        capability_gate: Any = None,
    ) -> Optional[str]:
        """Run CapabilityGate permission/policy checks before side-effect approval."""
        effective_context = (
            security_context if security_context is not None else self.security_context
        )
        if effective_context is None:
            return None
        gate = capability_gate if capability_gate is not None else self.capability_gate
        if gate is None:
            from .security import CapabilityGate

            gate = CapabilityGate()
        spec = self._build_tool_capability_spec(tool_name, side_effect)
        arguments = tool_params if isinstance(tool_params, dict) else {}
        try:
            await gate.authorize(spec, "tools", arguments, effective_context)
        except Exception as error:
            # Fail closed: permission/policy failures block before approval
            # and before any idempotency reservation.
            return format_error_code(
                "LA-POLICY",
                f"tool `{tool_name}` is not permitted by capability policy: {error}",
            )
        return None

    async def _authorize_side_effect(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any = None,
        approval_token: Any = None,
        capability_gate: Any = None,
    ) -> Optional[str]:
        """Side-effect execution boundary.

        Phase 2 allows explicitly declared ``read_only`` tools. All other
        classifications (``write``, ``external``, ``unknown``, including
        unannotated tools) require a valid, one-time :class:`ApprovalToken`
        bound to the current identity, tool name/version, canonical parameter
        digest, H2 idempotency key, and validity period. The base implementation
        performs verification and atomic consumption here; stage-1 test hooks
        that override this method keep their original signature.
        """
        if side_effect == SIDE_EFFECT_READ_ONLY:
            return None
        approval_context = _APPROVAL_DISPATCH_CONTEXT.get() or {}
        return await self._verify_and_consume_approval(
            tool_name,
            side_effect,
            tool_params,
            security_context=security_context,
            approval_token=approval_token,
            approval_context=approval_context,
        )

    async def _check_execution_boundary(
        self,
        tool_name: str,
        side_effect: str,
        tool_params: Dict[str, Any],
        *,
        security_context: Any = None,
        approval_token: Any = None,
        capability_gate: Any = None,
    ) -> Optional[str]:
        effective_context = (
            security_context if security_context is not None else self.security_context
        )
        permission_error = await self._authorize_tool_permissions(
            tool_name,
            side_effect,
            tool_params,
            security_context=effective_context,
            capability_gate=capability_gate,
        )
        if permission_error:
            return permission_error
        return await self._authorize_side_effect(
            tool_name,
            side_effect,
            tool_params,
            security_context=effective_context,
            approval_token=approval_token,
            capability_gate=capability_gate,
        )

    async def mark_unknown(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Mark a keyed tool execution as unknown (for manual recovery)."""
        key = self._build_idempotency_key(tool_name, tool_params, session_id)
        await self.idempotency_store.mark_unknown(key, reason)
        self._freeze_ledger_entry(key, reason)

    async def reconcile(
        self,
        tool_name: str,
        tool_params: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        status: str,
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Reconcile an ``unknown`` keyed tool execution.

        Builds the same idempotency key as :meth:`dispatch` and asks the store
        to resolve it to ``status="completed"`` (with *result*) or
        ``status="failed"`` (with *error*). The side-effect ledger is converged
        before the H2 record so a ledger write failure leaves the key unknown
        and the reconciliation can be retried.
        """
        key = self._build_idempotency_key(tool_name, tool_params, session_id)
        if status not in ("completed", "failed"):
            raise ValueError("reconcile status must be `completed` or `failed`")
        if status == "completed":
            if error is not None:
                raise ValueError("completed reconciliation must not include an error")
        elif not isinstance(error, BaseException):
            raise TypeError(
                "failed reconciliation requires an exception instance as error"
            )
        lookup = await self._lookup_idempotency_outcome(self.idempotency_store, key)
        if lookup is not None and lookup[0] == "unknown":
            if status == "completed":
                from .persistent.idempotency import ControlStoreIdempotencyStore

                if isinstance(self.idempotency_store, ControlStoreIdempotencyStore):
                    try:
                        from .persistent.store import dumps

                        dumps(result)
                    except (TypeError, ValueError):
                        # Let the durable store raise its canonical validation
                        # error without mutating the ledger first.
                        await self.idempotency_store.reconcile(
                            key, status=status, result=result, error=error
                        )
                        return
            # H2 is still unknown: converge its ledger hold first. Reversing the
            # order could leave a terminal H2 key with a stuck reserved hold.
            self._reconcile_ledger_entry(key, status)
            await self.idempotency_store.reconcile(
                key, status=status, result=result, error=error
            )
            return
        # Missing/non-unknown key (or a custom store without a lookup): preserve
        # the store's own validation/state error first, then converge the ledger.
        await self.idempotency_store.reconcile(
            key, status=status, result=result, error=error
        )
        self._reconcile_ledger_entry(key, status)

    def _freeze_ledger_entry(self, key: str, reason: Optional[str]) -> None:
        ledger = self.ledger
        if ledger is None:
            return
        try:
            record = ledger.get(key)
        except Exception:
            record = None
        if record is None:
            return
        if record.get("status") in ("reserved", "frozen"):
            self._freeze_ledger_reservation(ledger, key, reason)

    def _reconcile_ledger_entry(self, key: str, status: str) -> None:
        ledger = self.ledger
        if ledger is None:
            return
        target = {"completed": "settled", "failed": "released"}.get(status)
        if target is None:
            return
        try:
            record = ledger.get(key)
        except Exception:
            record = None
        if record is None:
            # Read-only tools or executions without a ledger hold have nothing
            # to settle or release.
            return
        current = record.get("status")
        if current == target:
            return
        if current == "reserved":
            # Recovery path when the process died between reserve and freeze,
            # or when the freeze write itself failed. The reconciliation verdict
            # is already decided, so converge the hold directly instead of
            # requiring another freeze write that may fail again.
            if target == "settled":
                ledger.settle(key)
            else:
                ledger.release(key)
            return
        ledger.reconcile(key, status=target)

    async def _invoke_tool(self, tool_name: str, tool_params: Dict[str, Any]) -> str:
        tool_call = self.function_mappings[tool_name]
        # 处理不同类型的工具
        if inspect.iscoroutinefunction(tool_call):
            # 异步函数 - 直接 await 获取结果
            result = await tool_call(**tool_params)
        elif inspect.isasyncgenfunction(tool_call):
            # 异步生成器 - 收集所有结果（AsyncGenerator 无法由同步调用链消费）
            chunks = [chunk async for chunk in tool_call(**tool_params)]
            result = chunks[0] if len(chunks) == 1 else "".join(str(c) for c in chunks)
        else:
            # 同步普通函数 - 放到默认线程池执行，避免阻塞事件循环，使
            # asyncio.wait_for(timeout=...) 能按时取消等待。
            # 注意：线程本身不可被杀；超时仅取消等待，工作线程仍可能继续运行
            # 并完成副作用。调用方必须按 unknown 语义处理超时（_execute_as_owner
            # 会 mark_unknown 并对账），不得宣称执行已被取消。
            result = await asyncio.to_thread(functools.partial(tool_call, **tool_params))
        # 将结果转换为字符串（OpenAI 要求 tool content 必须是字符串）
        return self._serialize_result(result)

    @staticmethod
    def _format_tool_exception(e: Exception) -> str:
        # Return a stable error code plus the exception type only; never
        # include exception text, tool arguments, or tracebacks.
        return (
            f"{format_aegis_agent_error(e, 'execute tool', default_code='LA-TOOL')} "
            f"({type(e).__name__})"
        )

    async def _execute_tool(self, tool_name: str, tool_params: Dict[str, Any]) -> str:
        try:
            return await self._invoke_tool(tool_name, tool_params)
        except (TimeoutError, asyncio.TimeoutError):
            # 超时属于结果未知，交给 dispatch 记录 unknown 并对账。
            raise
        except Exception as e:
            return self._format_tool_exception(e)

    def _serialize_result(self, result: Any) -> str:
        """将任意类型的结果序列化为字符串"""
        if result is None:
            return "Tool executed successfully (no output)"
        elif isinstance(result, (dict, list)):
            return json.dumps(result, ensure_ascii=False)
        else:
            return str(result)

    def _validate_tool_params(self, tool_name: str, tool_params: Dict[str, Any]) -> str | None:
        """Validate required tool parameters and basic JSON-schema-like types."""
        tool_info = self.function_info.get(tool_name) or {}
        params = tool_info.get("tool_params") or []
        if not params:
            return None

        if not isinstance(tool_params, dict):
            return format_error_code("LA-TOOL", f"Tool `{tool_name}` arguments must be an object.")

        for param in params:
            name = param.get("name")
            if not name:
                continue
            required = bool(param.get("required", False))
            if required and name not in tool_params:
                return format_error_code("LA-TOOL", f"Tool `{tool_name}` missing required parameter `{name}`.")
            if name in tool_params and not self._matches_declared_type(tool_params[name], param.get("type")):
                expected = param.get("type")
                actual = type(tool_params[name]).__name__
                return format_error_code(
                    "LA-TOOL",
                    f"Tool `{tool_name}` parameter `{name}` expected `{expected}`, got `{actual}`.",
                )
        return None

    @staticmethod
    def _matches_declared_type(value: Any, declared_type: Any) -> bool:
        if declared_type is None:
            return True
        if isinstance(declared_type, str):
            normalized = declared_type.lower()
        else:
            normalized = str(declared_type).lower()

        if normalized in ("string", "str"):
            return isinstance(value, str)
        if normalized in ("integer", "int"):
            return isinstance(value, int) and not isinstance(value, bool)
        if normalized in ("number", "float"):
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if normalized in ("boolean", "bool"):
            return isinstance(value, bool)
        if normalized in ("array", "list"):
            return isinstance(value, list)
        if normalized in ("object", "dict"):
            return isinstance(value, dict)
        return True

    async def async_stream_generator(self, async_gen: AsyncGenerator) -> AsyncGenerator[str, None]:
        async for chunk in async_gen:
            yield chunk

    def stream_generator(self, sync_gen: Generator) -> Generator[str, None, None]:
        for chunk in sync_gen:
            yield chunk
