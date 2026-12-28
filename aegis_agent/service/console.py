"""Owner-scoped console configuration and adapters for the existing runtime APIs."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from .models import json_dumps, utc_now
from .runner import AegisAgentRunner, RunCancelled, extract_query

ROOT = Path(__file__).resolve().parents[2]
KINDS = {'models', 'agents', 'mcp', 'workflows', 'evaluations', 'memory'}
BAILIAN_BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
BAILIAN_KEY_ENV = 'BAILIAN_API_KEY'
MODEL_KEY_ENDPOINTS = {
    BAILIAN_KEY_ENV: BAILIAN_BASE_URL,
    'DASHSCOPE_API_KEY': BAILIAN_BASE_URL,
    'DEEPSEEK_API_KEY': 'https://api.deepseek.com',
    'OPENAI_API_KEY': 'https://api.openai.com/v1',
    'OPENROUTER_API_KEY': 'https://openrouter.ai/api/v1',
}
MODEL_KEY_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,127}')


class ModelConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=160)
    base_url: str = Field(min_length=1, max_length=1000)
    api_key: str = Field(default='', max_length=4096)
    api_key_source: Literal['manual', 'env', 'bailian_env'] = 'manual'
    api_key_env: str = Field(default='', max_length=128)


class AgentConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    model_id: str = ''
    instructions: str = Field(default='', max_length=30000)
    tools: list[str] = Field(default_factory=list, max_length=20)
    skills: list[str] = Field(default_factory=list, max_length=50)
    mcp_ids: list[str] = Field(default_factory=list, max_length=30)
    memory: bool = False
    tree_of_thought: bool = False
    self_learning: bool = False
    max_retry: int = Field(default=3, ge=1, le=10)
    model_calls: int = Field(default=20, ge=1, le=100)
    tool_calls: int = Field(default=30, ge=0, le=200)
    tokens: int = Field(default=32000, ge=1, le=1000000)
    seconds: int = Field(default=300, ge=1, le=3600)
    blocked_terms: str = Field(default='', max_length=10000)


class MCPConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    url: str = Field(min_length=1, max_length=1000)
    transport: str = 'streamable-http'
    api_key: str = Field(default='', max_length=4096)


class FlowStep(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    agent_id: str = ''
    depends_on: list[str] = Field(default_factory=list, max_length=30)
    instruction: str = Field(default='', max_length=10000)
    max_retry: int = Field(default=1, ge=1, le=3)


class WorkflowConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    steps: list[FlowStep] = Field(min_length=1, max_length=20)


class EvalCase(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    query: str = Field(min_length=1, max_length=30000)
    expected: str = Field(default='', max_length=10000)
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)


class EvaluationConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    agent_id: str = ''
    cases: list[EvalCase] = Field(min_length=1, max_length=50)


class MemoryConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=30000)


SCHEMAS = dict(models=ModelConfig, agents=AgentConfig, mcp=MCPConfig,
               workflows=WorkflowConfig, evaluations=EvaluationConfig, memory=MemoryConfig)


class ExecutionRequest(BaseModel):
    query: str = Field(default='', max_length=100000)
    mode: str = 'agent'
    agent_id: str = ''
    workflow_id: str = ''
    evaluation_id: str = ''
    session_id: str = ''
    idempotency_key: str = Field(min_length=1, max_length=256)


def validate_url(value):
    from urllib.parse import urlsplit
    parsed = urlsplit(value)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('请填写不含账号、密钥和查询参数的 HTTP(S) 服务地址')


AGENT_MODEL_REQUIRED = '请先在「模型连接」添加模型连接，并为 Agent 绑定模型'


def model_key_endpoints():
    """Only the service operator can bind an environment key to an endpoint."""
    endpoints = MODEL_KEY_ENDPOINTS.copy()
    try:
        configured = json.loads(os.environ.get('AEGIS_MODEL_KEY_ENDPOINTS', '{}'))
    except ValueError:
        return endpoints
    if not isinstance(configured, dict):
        return endpoints
    for name, url in configured.items():
        if not MODEL_KEY_NAME.fullmatch(name) or not isinstance(url, str) or not url.startswith('https://'):
            continue
        try:
            validate_url(url)
        except ValueError:
            continue
        endpoints[name.upper() if os.name == 'nt' else name] = url.rstrip('/')
    return endpoints


def discover_model_key_variables():
    endpoints = model_key_endpoints()
    return [
        dict(name=name, base_url=endpoints.get(name))
        for name in sorted(os.environ, key=str.casefold)
        if (name in endpoints or (MODEL_KEY_NAME.fullmatch(name)
                                   and re.search(r'(?:^|_)(?:API_KEY|LLM)(?:_|$)', name, re.IGNORECASE)))
        and os.environ.get(name, '').strip()
    ]


def model_key_variable(model):
    if model.get('api_key_source') == 'bailian_env':
        return BAILIAN_KEY_ENV
    if model.get('api_key_source') == 'env':
        return model.get('api_key_env', '')
    return None


def bound_model_key_endpoint(name, base_url):
    lookup_name = name.upper() if os.name == 'nt' else name
    endpoint = model_key_endpoints().get(lookup_name)
    if not endpoint:
        raise ValueError('请先为所选环境变量配置模型 API 地址')
    if base_url.rstrip('/') != endpoint:
        raise ValueError('模型 API 地址与所选环境变量的绑定地址不一致')
    return endpoint


def resolve_model_key(model):
    name = model_key_variable(model)
    if name is None:
        return model.get('api_key', '')
    bound_model_key_endpoint(name, model.get('base_url', ''))
    key = os.environ.get(name, '').strip()
    if not key:
        raise ValueError(f'控制台进程未设置 {name}，请设置后重启控制台')
    return key

MODEL_TEST_TIMEOUT = 10
MCP_TEST_TIMEOUT = 20
MAX_MODEL_RESPONSE_BYTES = 512 * 1024


def build_models_url(base_url):
    return str(base_url).rstrip('/') + '/models'


def http_get_json(url, headers, timeout=MODEL_TEST_TIMEOUT):
    """Perform a limited HTTP GET and return (status, parsed_json_or_none)."""
    import urllib.error
    import urllib.request
    request = urllib.request.Request(url, method='GET')
    for name, value in headers.items():
        if name.lower() == 'authorization':
            request.add_unredirected_header(name, value)
        else:
            request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, 'status', None)
            if status is None:
                status = response.getcode()
            raw = response.read(MAX_MODEL_RESPONSE_BYTES)
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            exc.close()
        except Exception:
            pass
        return status, None
    if status != 200:
        return status, None
    try:
        return status, json.loads(raw.decode('utf-8', 'replace'))
    except (ValueError, UnicodeError):
        return status, None


def fetch_model_ids(base_url, api_key, timeout=MODEL_TEST_TIMEOUT):
    """GET {base_url}/models and return (status, model_ids_or_none)."""
    headers = {'Authorization': 'Bearer ' + api_key, 'Accept': 'application/json'}
    status, payload = http_get_json(build_models_url(base_url), headers, timeout=timeout)
    if status != 200:
        return status, None
    if not isinstance(payload, dict) or not isinstance(payload.get('data', []), list):
        return status, None
    model_ids = []
    for item in payload.get('data', []):
        if isinstance(item, dict) and isinstance(item.get('id'), str):
            model_ids.append(item['id'])
        elif isinstance(item, str):
            model_ids.append(item)
    return status, model_ids


def run_model_connection_test(base_url, model_name, api_key, *, missing_key_message=None):
    failed = dict(ok=False, status=None, model_found=False, models_count=None, message='')
    if not api_key:
        return dict(failed, message=missing_key_message or '请先在模型连接中填写 API Key 再测试连接')
    try:
        status, model_ids = fetch_model_ids(base_url, api_key, timeout=MODEL_TEST_TIMEOUT)
    except Exception:
        return dict(failed, message='连接失败：无法访问模型服务，请检查服务地址与网络')
    if status == 200 and model_ids is not None:
        count = len(model_ids)
        found = model_name in model_ids
        message = (f'连接成功，已找到模型「{model_name}」，共 {count} 个可用模型' if found
                   else f'连接成功，但模型列表中未找到「{model_name}」，共 {count} 个可用模型')
        return dict(ok=True, status=200, model_found=found, models_count=count, message=message)
    if status in {401, 403}:
        return dict(failed, status=status, message=f'连接失败：API Key 无效或无权限（HTTP {status}）')
    if status == 200:
        return dict(failed, status=200, message='连接失败：模型服务返回的模型列表格式无法识别')
    if status is not None:
        return dict(failed, status=status, message=f'连接失败：模型服务返回异常响应（HTTP {status}），请检查服务地址')
    return dict(failed, message='连接失败：无法访问模型服务，请检查服务地址与网络')


def mcp_server_config(item):
    api_key = item.get('api_key', '')
    headers = {'Authorization': 'Bearer ' + api_key} if api_key else {}
    return dict(url=item['url'], transport=item['transport'], headers=headers)


async def _mcp_interact(name, config, tool=None, arguments=None):
    from ..mcp_client_manager import MCPClientManager
    from ..tools import ToolRegistry
    manager = MCPClientManager({'mcpServers': {name: config}}, ToolRegistry())
    try:
        await manager._create_session(name, config)
        if tool is None:
            response = await manager.session.list_tools()
            return response.tools
        response = await manager.session.call_tool(tool, arguments or {})
        return '\n'.join(getattr(c, 'text', str(c)) for c in response.content)
    finally:
        await manager.cleanup()


def discover_mcp_tools(config, timeout=MCP_TEST_TIMEOUT):
    import asyncio
    return asyncio.run(asyncio.wait_for(_mcp_interact('probe', config), timeout=timeout))


def sanitize_error_text(text, secrets=()):
    text = str(text or '')
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), '***')
    return re.sub(r'(?i)bearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer ***', text)


def run_mcp_connection_test(config):
    try:
        tools = discover_mcp_tools(mcp_server_config(config), timeout=MCP_TEST_TIMEOUT)
    except Exception as exc:
        if isinstance(exc, TimeoutError) or type(exc).__name__ == 'TimeoutError':
            reason = f'连接超时（约 {MCP_TEST_TIMEOUT} 秒），请检查服务地址与网络'
        else:
            lines = str(exc).strip().splitlines()
            reason = sanitize_error_text(lines[0], [config.get('api_key', '')])[:200] if lines else '请检查服务地址、传输方式与 API Key'
        return dict(ok=False, tools=[], count=0, message='MCP 工具发现失败：' + reason)
    public_tools = []
    for tool in tools or []:
        if isinstance(tool, dict):
            name, description = tool.get('name', ''), tool.get('description', '')
        else:
            name, description = getattr(tool, 'name', ''), getattr(tool, 'description', '')
        public_tools.append(dict(name=str(name or ''), description=str(description or '')))
    count = len(public_tools)
    message = f'连接成功，发现 {count} 个可用工具' if count else '连接成功，但未发现任何工具'
    return dict(ok=True, tools=public_tools, count=count, message=message)


def deletion_reference_message(registry, owner, kind, object_id):
    if kind in {'models', 'mcp'}:
        agents = registry.list(owner, 'agents')
        if kind == 'models':
            referrers = [a for a in agents if a.get('model_id') == object_id]
        else:
            referrers = [a for a in agents if object_id in (a.get('mcp_ids') or [])]
        if referrers:
            names = [str(a.get('name') or a.get('id') or '') for a in referrers]
            sample = '、'.join(names[:5])
            more = f' 等 {len(names)} 个' if len(names) > 5 else ''
            target = '模型' if kind == 'models' else 'MCP 配置'
            return f'该{target}正被 {len(names)} 个 Agent 引用（{sample}{more}），请先解除引用后再删除'
    if kind == 'agents':
        references = []
        for workflow in registry.list(owner, 'workflows'):
            steps = workflow.get('steps', [])
            if any(isinstance(step, dict) and step.get('agent_id') == object_id for step in steps):
                references.append('工作流「' + str(workflow.get('name') or workflow.get('id') or '') + '」')
        for evaluation in registry.list(owner, 'evaluations'):
            if evaluation.get('agent_id') == object_id:
                references.append('评测「' + str(evaluation.get('name') or evaluation.get('id') or '') + '」')
        if references:
            sample = '、'.join(references[:5])
            more = f' 等 {len(references)} 个' if len(references) > 5 else ''
            return f'该 Agent 正被 {len(references)} 个配置引用（{sample}{more}），请先解除引用后再删除'
    return ''


def require_agent_model(registry, owner, agent_id, *, config=None):
    """Ensure an agent exists and is bound to a model with an API key."""
    if not agent_id:
        raise ValueError(AGENT_MODEL_REQUIRED)
    if config is None:
        try:
            config = registry.get(owner, 'agents', agent_id)
        except KeyError as exc:
            raise ValueError(AGENT_MODEL_REQUIRED) from exc
    if not config.get('model_id'):
        raise ValueError(AGENT_MODEL_REQUIRED)
    try:
        model = registry.get(owner, 'models', config['model_id'])
    except KeyError as exc:
        raise ValueError(AGENT_MODEL_REQUIRED) from exc
    api_key = resolve_model_key(model)
    if not api_key:
        raise ValueError(AGENT_MODEL_REQUIRED)
    return dict(model, api_key=api_key)


class ConsoleRegistry:
    def __init__(self, store):
        self.store = store
        self.session_locks = {}
        self.lock = threading.RLock()
        with store._transaction() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS console_objects (
                owner TEXT NOT NULL, kind TEXT NOT NULL, id TEXT NOT NULL,
                payload TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY(owner, kind, id))''')

    def list(self, owner, kind):
        with self.store._lock:
            rows = self.store._conn.execute('SELECT id,payload,updated_at FROM console_objects WHERE owner=? AND kind=? ORDER BY updated_at DESC LIMIT 1000', (owner, kind)).fetchall()
        return [dict(json.loads(r['payload']), id=r['id'], updated_at=r['updated_at']) for r in rows]

    def get(self, owner, kind, object_id):
        with self.store._lock:
            row = self.store._conn.execute('SELECT payload,updated_at FROM console_objects WHERE owner=? AND kind=? AND id=?', (owner, kind, object_id)).fetchone()
        if row is None:
            raise KeyError('配置不存在或不属于当前用户')
        return dict(json.loads(row['payload']), id=object_id, updated_at=row['updated_at'])

    def put(self, owner, kind, value, object_id=None):
        object_id = object_id or uuid4().hex
        clean = {k: v for k, v in value.items() if k not in {'id', 'updated_at', 'has_key'}}
        with self.store._transaction() as db:
            db.execute('INSERT INTO console_objects VALUES (?,?,?,?,?) ON CONFLICT(owner,kind,id) DO UPDATE SET payload=excluded.payload,updated_at=excluded.updated_at', (owner, kind, object_id, json_dumps(clean), utc_now()))
        return self.get(owner, kind, object_id)

    def delete(self, owner, kind, object_id):
        self.get(owner, kind, object_id)
        with self.store._transaction() as db:
            db.execute('DELETE FROM console_objects WHERE owner=? AND kind=? AND id=?', (owner, kind, object_id))

    @staticmethod
    def public(value):
        result = {k: v for k, v in value.items() if k != 'api_key'}
        if 'api_key' in value:
            result['has_key'] = bool(value['api_key'])
        name = model_key_variable(value)
        if name is not None:
            result.update(api_key_source='env', api_key_env=name)
            try:
                result['has_key'] = bool(resolve_model_key(value))
            except ValueError:
                result['has_key'] = False
        return result

    def session_store(self, owner):
        return RegistrySessionStore(self, owner)

    def session_lock(self, owner, session_id):
        with self.lock:
            return self.session_locks.setdefault((owner, session_id), threading.Lock())

    def skills(self):
        from ..skills import SkillManager
        manager = SkillManager([str(ROOT / 'skills')])
        return [dict(id=Path(s.path).name, name=s.name, description=s.description,
                     has_scripts=s.has_scripts, has_references=s.has_references)
                for s in manager.discover_skills()]


class RegistrySessionStore:
    """SessionStore backed by the console's owner-scoped SQLite records."""
    def __init__(self, registry, owner):
        self.registry, self.owner = registry, owner

    def create(self, session=None, *, metadata=None):
        from ..session import Session
        session = session or Session(metadata=metadata or {})
        with self.registry.store._lock:
            if self.get(session.session_id):
                raise ValueError('会话已经存在')
            self.save(session)
        return session

    def get(self, session_id):
        from ..session import Session
        try:
            return Session.from_dict(self.registry.get(self.owner, 'sessions', session_id)['session'])
        except KeyError:
            return None

    def save(self, session):
        session.validate()
        self.registry.put(self.owner, 'sessions', {'name':session.metadata.get('name', '会话 ' + session.session_id[:8]), 'session': session.to_dict()}, session.session_id)

    def list(self, *, limit=100):
        from ..session import Session
        return [Session.from_dict(x['session']) for x in self.registry.list(self.owner, 'sessions')[:limit]]

    def delete(self, session_id):
        raise ValueError('会话保留用于审计，请使用新会话或分支')


class ConsoleMemory:
    def __init__(self, registry, owner):
        self.registry, self.owner = registry, owner

    def retrieve(self, query, user_id):
        words = set(re.findall(r'\w+', query.lower()))
        records = self.registry.list(self.owner, 'memory')
        records.sort(key=lambda x: sum(w in x['content'].lower() for w in words), reverse=True)
        return {'results': [{'memory': r['content'], 'metadata': {'user_id': user_id}} for r in records[:5]]}

    def store(self, data, user_id, metadata=None):
        # Automatic ingestion is intentionally separate from promoted records.
        return None


class ConsoleRuntime:
    def __init__(self, execution, registry, fallback):
        self.execution, self.registry, self.fallback = execution, registry, fallback

    def emit(self, token, event_type, data):
        self.execution.append_event(token.run_id, event_type, data)

    def make_agent(self, owner, agent_id, token):
        from ..core import AegisAgent
        from ..runtime import BudgetLimits
        from ..builtin_tools.safe_expression import safe_expression
        if not agent_id:
            raise ValueError(AGENT_MODEL_REQUIRED)
        try:
            config = self.registry.get(owner, 'agents', agent_id)
        except KeyError as exc:
            raise ValueError(AGENT_MODEL_REQUIRED) from exc
        model = require_agent_model(self.registry, owner, agent_id, config=config)
        def audit(context):
            # Deliberately exclude payloads: credentials or private tool arguments
            # must not be copied from hook internals into general event streams.
            self.emit(token, 'agent.' + context.phase, {'agent': config['name'], 'phase': context.phase})
        blocked = [x.strip().lower() for x in config['blocked_terms'].splitlines() if x.strip()]
        def guard(value, context):
            return '输入触发 Agent 安全规则' if any(x in str(value).lower() for x in blocked) else True
        valid_skills = {s['id'] for s in self.registry.skills()}
        requested_skills = config['skills']
        instructions = config['instructions']
        if requested_skills:
            for skill in requested_skills:
                if skill not in valid_skills:
                    raise ValueError('Skill 已不存在：' + skill)
            # Restrict discovery to the selected skill directories via a small
            # manager adapter; no client-provided filesystem paths are accepted.
        kwargs = dict(name=config['name'], instructions=instructions,
                      tools=[safe_expression] if 'safe_expression' in config['tools'] else [],
                      skills_directories=[str(ROOT / 'skills')], auto_discover_skills=bool(requested_skills),
                      tree_of_thought=config['tree_of_thought'], self_learning=config['self_learning'],
                      memory=ConsoleMemory(self.registry, owner) if config['memory'] else None,
                      session_store=self.registry.session_store(owner),
                      budget_limits=BudgetLimits(model_calls=config['model_calls'], tool_calls=config['tool_calls'], tokens=config['tokens'], seconds=config['seconds']),
                      hooks=[audit], input_guardrails=[guard] if blocked else [])
        kwargs.update(model=model['model'], base_url=model['base_url'], api_key=model['api_key'])
        agent = AegisAgent(**kwargs)
        if requested_skills and getattr(agent, 'skill_manager', None):
            agent.skill_manager.skills = {name:s for name,s in agent.skill_manager.skills.items() if Path(s.path).name in requested_skills}
        mcp = {}
        for mid in config['mcp_ids']:
            item = self.registry.get(owner, 'mcp', mid)
            mcp[item['name']] = mcp_server_config(item)
        if mcp:
            self.register_mcp(agent, mcp, token)
        return agent, config

    def register_mcp(self, agent, configs, token):
        """Discover tools and open a fresh MCP session per call on its own loop.

        Each async context is entered and exited in the same task; connections
        are never shared across the sync agent's private event loops.
        """
        import asyncio
        from ..mcp_client_manager import MCPClientManager

        for index, (name, config) in enumerate(configs.items()):
            try:
                tools = asyncio.run(asyncio.wait_for(_mcp_interact(name, config), timeout=20))
            except Exception:
                raise RuntimeError(f'MCP 工具发现失败：无法连接 MCP 服务「{name}」，请检查服务地址、传输方式与 API Key') from None
            for tool in tools:
                schema = MCPClientManager._tool_input_schema(tool)
                public_name = ('mcp_' + str(index) + '_' + re.sub(r'[^a-zA-Z0-9_-]', '_', tool.name))[:64]
                def build_tool(tool_name, server_name, server_config):
                    async def call(**arguments):
                        try:
                            return await asyncio.wait_for(_mcp_interact(server_name, server_config, tool_name, arguments), timeout=120)
                        except Exception:
                            raise RuntimeError(f'MCP 工具调用失败：服务「{server_name}」工具「{tool_name}」执行失败，请检查 MCP 服务状态') from None
                    return call
                call = build_tool(tool.name, name, config)
                call.tool_info = dict(tool_name=public_name, tool_description=tool.description or tool.name,
                    side_effect='external', tool_params=[dict(v, name=k, required=k in schema.get('required', []))
                    for k,v in schema.get('properties', {}).items()])
                if not agent.tool_registry.register_tool(call):
                    raise ValueError('MCP 工具注册失败')
            self.emit(token, 'mcp.connected', {'server':name, 'tools':len(tools)})

    def __call__(self, input_value, cancellation_token, approval_hook=None):
        if not isinstance(input_value, dict) or 'console' not in input_value:
            return self.fallback(input_value, cancellation_token, approval_hook=approval_hook)
        record = self.execution.get(cancellation_token.run_id)
        owner = record.owner or 'local-dev'
        options = input_value['console']
        query = extract_query(input_value)
        mode = options.get('mode', 'agent')
        sid = options.get('session_id', '')
        lock = self.registry.session_lock(owner, sid or cancellation_token.run_id)
        if not lock.acquire(blocking=False):
            raise ValueError('该会话正在执行，请等待完成或新建会话')
        try:
            if cancellation_token.cancelled:
                raise RunCancelled('cancelled')
            if mode == 'workflow':
                from ..flow import LightFlow
                flow_config = self.registry.get(owner, 'workflows', options['workflow_id'])
                flow = LightFlow()
                for step in flow_config['steps']:
                    agent, _ = self.make_agent(owner, step['agent_id'], cancellation_token)
                    wrapped = AgentTarget(self, agent, cancellation_token, approval_hook)
                    instruction = step['instruction']
                    def build_query(query, results, instruction=instruction):
                        return instruction + '\n任务：' + query + '\n前序结果：' + json_dumps({k: str(v) for k,v in results.items()})
                    flow.step(step['name'], agent=wrapped, depends_on=step['depends_on'], query=build_query, max_retry=step['max_retry'])
                result = flow.run(query, run_id=cancellation_token.run_id, trace=True, cancellation_token=cancellation_token)
                if result.error:
                    raise RuntimeError(result.error)
                return asdict(result)
            if mode == 'evaluation':
                from ..evaluation import LightEvaluator, EvaluationCase
                config = self.registry.get(owner, 'evaluations', options['evaluation_id'])
                agent, _ = self.make_agent(owner, config['agent_id'], cancellation_token)
                target = AgentTarget(self, agent, cancellation_token, approval_hook)
                cases = [EvaluationCase(name=c['name'],query=c['query'], expected_output_contains=(c['expected'],) if c['expected'] else (), expected_tools=tuple(c['expected_tools']),forbidden_tools=tuple(c['forbidden_tools'])) for c in config['cases']]
                report = LightEvaluator().run(target, cases).to_dict()
                if cancellation_token.cancelled:
                    raise RunCancelled('cancelled')
                return report
            agent, config = self.make_agent(owner, options.get('agent_id', ''), cancellation_token)
            target = AgentTarget(self, agent, cancellation_token, approval_hook)
            result = target.run(query, session_id=sid or None, max_retry=config['max_retry'], user_id=owner, use_skills=bool(config['skills']))
            if getattr(result, 'error', None):
                raise RuntimeError(result.error)
            return asdict(result) if is_dataclass(result) else result
        finally:
            lock.release()


class AgentTarget:
    def __init__(self, runtime, agent, token, approval):
        self.runtime, self.agent, self.token, self.approval = runtime, agent, token, approval

    def run(self, query, **kwargs):
        if self.token.cancelled:
            raise RunCancelled('cancelled')
        from ..tools import approval_runtime_context
        kwargs.update(trace=True, result_format='object', cancellation_token=self.token)
        kwargs.pop('tools', None)
        context = AegisAgentRunner._configure_approval(self.agent, self.approval, self.token) if self.approval else None
        with approval_runtime_context(hook=self.approval, security_context=context):
            result = self.agent.run(query, **kwargs)
        if getattr(result, 'error', None):
            raise RuntimeError(result.error)
        return result


def install_console_api(app, execution, registry, enabled, current_subject, auth_mode):
    def owner(request):
        return current_subject(request)

    @app.get('/platform/approvals')
    def pending_approvals(request: Request):
        subject = owner(request)
        with execution.store._lock:
            rows = execution.store._conn.execute(
                'SELECT a.* FROM approvals a JOIN runs r ON r.id=a.run_id '
                'WHERE a.status=? AND r.owner=? ORDER BY a.created_at LIMIT 1000',
                ('pending', subject)).fetchall()
        return {'approvals':[execution.store._row_to_approval(row).to_dict() for row in rows]}

    @app.get('/platform/metrics')
    def platform_metrics(request: Request):
        owner(request)
        path = ROOT / 'metrics-report.json'
        if not path.is_file():
            return {'available': False}
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {'available': False, 'error': 'metrics report unreadable'}
        if not isinstance(data, dict):
            return {'available': False, 'error': 'metrics report invalid'}
        return {'available': True, **data}

    @app.get('/platform/state')
    def snapshot(request: Request):
        subject = owner(request)
        data = {kind:[registry.public(v) for v in registry.list(subject, kind)] for kind in sorted(KINDS)}
        data['sessions'] = [dict(id=s['id'],name=s['name'],updated_at=s['updated_at'],events=len(s['session']['events'])) for s in registry.list(subject, 'sessions')]
        data['skills'] = registry.skills()
        data['model_key_variables'] = discover_model_key_variables()
        data['health'] = dict(runtime_enabled=enabled, auth_mode=auth_mode,
                              models_configured=sum(1 for model in data['models'] if model.get('has_key')),
                              agents_configured=len(data['agents']),
                              max_workers=execution.max_workers if hasattr(execution,'max_workers') else None,
                              mcp_available=importlib.util.find_spec('mcp') is not None,
                              research_available=importlib.util.find_spec('LightResearch') is not None)
        return data

    @app.get('/platform/skills/{skill_id}')
    def skill_detail(skill_id: str, request: Request):
        if skill_id not in {s['id'] for s in registry.skills()}:
            raise HTTPException(404, 'Skill 不存在')
        path = (ROOT / 'skills' / skill_id / 'SKILL.md').resolve()
        if not path.is_relative_to((ROOT / 'skills').resolve()):
            raise HTTPException(404, 'Skill 不存在')
        return {'content':path.read_text(encoding='utf-8')[:100000]}

    @app.get('/platform/sessions/{session_id}')
    def session_detail(session_id: str, request: Request):
        session = registry.session_store(owner(request)).get(session_id)
        if not session:
            raise HTTPException(404, '会话不存在')
        return session.to_dict()

    @app.post('/platform/sessions/{session_id}/{action}')
    def session_action(session_id: str, action: str, request: Request):
        subject = owner(request)
        lock = registry.session_lock(subject, session_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, '该会话正在执行，请等待完成')
        try:
            store = registry.session_store(subject)
            session = store.get(session_id)
            if not session:
                raise HTTPException(404, '会话不存在')
            if action == 'checkpoint':
                checkpoint = session.checkpoint(label='网页检查点')
                store.save(session)
                return checkpoint.to_dict()
            if action == 'fork':
                fork = session.fork()
                store.create(fork)
                return fork.to_dict()
            if action == 'replay':
                return session.replay().to_dict()
            raise HTTPException(404, '未知会话操作')
        finally:
            lock.release()

    @app.post('/platform/sessions')
    def new_session(request: Request):
        return registry.session_store(owner(request)).create(metadata={'name':'新会话'}).to_dict()

    @app.post('/platform/execute', status_code=202)
    def execute(payload: ExecutionRequest, request: Request):
        if not enabled:
            raise HTTPException(409, '当前服务使用自定义执行器；请使用支持控制台配置的启动入口')
        subject = owner(request)
        if payload.mode not in {'agent','workflow','evaluation'}:
            raise HTTPException(422, '未知执行模式')
        try:
            refs = [('agents',payload.agent_id),('workflows',payload.workflow_id),('evaluations',payload.evaluation_id)]
            for kind, oid in refs:
                if oid:
                    registry.get(subject, kind, oid)
            if payload.mode == 'workflow':
                if not payload.workflow_id:
                    raise ValueError('请选择要执行的配置')
                workflow = registry.get(subject, 'workflows', payload.workflow_id)
                for step in workflow.get('steps', []):
                    require_agent_model(registry, subject, step.get('agent_id', ''))
            if payload.mode == 'evaluation':
                if not payload.evaluation_id:
                    raise ValueError('请选择要执行的配置')
                evaluation = registry.get(subject, 'evaluations', payload.evaluation_id)
                require_agent_model(registry, subject, evaluation.get('agent_id', ''))
            if payload.mode == 'agent':
                require_agent_model(registry, subject, payload.agent_id)
            if payload.mode != 'evaluation' and not payload.query.strip():
                raise ValueError('请填写任务目标')
            if payload.session_id and not registry.session_store(subject).get(payload.session_id):
                raise KeyError('会话不存在')
            options = payload.model_dump(exclude={'query','idempotency_key'})
            record = execution.submit({'query':payload.query or '执行评测', 'console':options}, owner=subject, idempotency_key=payload.idempotency_key)
            return record.to_dict()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/platform/{kind}')
    def save_config(kind: str, payload: dict, request: Request):
        if kind not in KINDS:
            raise HTTPException(404, '未知配置类型')
        subject = owner(request)
        try:
            parsed = SCHEMAS[kind](**payload).model_dump()
            oid = payload.get('id')
            old = registry.get(subject, kind, oid) if oid else None
            if kind == 'models':
                if old and 'api_key_source' not in payload and not parsed['api_key']:
                    parsed['api_key_source'] = old.get('api_key_source', 'manual')
                    parsed['api_key_env'] = old.get('api_key_env', '')
                name = model_key_variable(parsed)
                if name is not None:
                    try:
                        parsed['base_url'] = bound_model_key_endpoint(name, parsed['base_url'])
                    except ValueError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    parsed['api_key_source'] = 'env'
                    parsed['api_key_env'] = name
                    parsed['api_key'] = ''
                else:
                    parsed['api_key_env'] = ''
            if 'api_key' in parsed and not parsed['api_key'] and old and model_key_variable(parsed) is None:
                parsed['api_key'] = old.get('api_key', '')
            if kind in {'models','mcp'}:
                validate_url(parsed['base_url'] if kind == 'models' else parsed['url'])
            if kind == 'mcp' and parsed['transport'] not in {'sse','streamable-http'}:
                raise ValueError('仅支持 SSE 和 Streamable HTTP')
            if kind == 'agents':
                if set(parsed['tools']) - {'safe_expression'}:
                    raise ValueError('工具不在已注册白名单中')
                if set(parsed['skills']) - {s['id'] for s in registry.skills()}:
                    raise ValueError('Skill 不存在')
                if not parsed['model_id']:
                    raise ValueError(AGENT_MODEL_REQUIRED)
                try:
                    registry.get(subject, 'models', parsed['model_id'])
                except KeyError as exc:
                    raise ValueError(AGENT_MODEL_REQUIRED) from exc
                for mid in parsed['mcp_ids']: registry.get(subject,'mcp',mid)
            if kind == 'workflows':
                from ..flow import LightFlow
                flow = LightFlow()
                for step in parsed['steps']:
                    if not step['agent_id']:
                        raise ValueError(AGENT_MODEL_REQUIRED)
                    try:
                        registry.get(subject,'agents',step['agent_id'])
                    except KeyError as exc:
                        raise ValueError(AGENT_MODEL_REQUIRED) from exc
                    flow.step(step['name'], agent=type('Validator',(),{'run':lambda self,*a,**k: None})(),depends_on=step['depends_on'])
                errors = flow.validate()['errors']
                if errors: raise ValueError('; '.join(errors))
            if kind == 'evaluations':
                if not parsed['agent_id']:
                    raise ValueError(AGENT_MODEL_REQUIRED)
                try:
                    registry.get(subject,'agents',parsed['agent_id'])
                except KeyError as exc:
                    raise ValueError(AGENT_MODEL_REQUIRED) from exc
            return registry.public(registry.put(subject, kind, parsed, oid))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (ValueError, TypeError) as exc:
            # Pydantic errors can embed raw submitted credentials, so do not
            # include validation input values in the public error response.
            raise HTTPException(422, '配置无效，请检查必填项、引用、数值范围与依赖关系') from exc

    @app.delete('/platform/{kind}/{object_id}')
    def delete_config(kind: str, object_id: str, request: Request):
        if kind not in KINDS:
            raise HTTPException(404, '未知配置类型')
        subject = owner(request)
        try:
            registry.get(subject, kind, object_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        conflict = deletion_reference_message(registry, subject, kind, object_id)
        if conflict:
            raise HTTPException(409, conflict)
        try:
            registry.delete(subject, kind, object_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {'deleted': True, 'kind': kind, 'id': object_id}

    @app.post('/platform/models/{object_id}/test')
    def test_model(object_id: str, request: Request):
        subject = owner(request)
        try:
            config = registry.get(subject, 'models', object_id)
        except KeyError as exc:
            raise HTTPException(404, '模型配置不存在或不属于当前用户') from exc
        try:
            api_key = resolve_model_key(config)
        except ValueError as exc:
            return run_model_connection_test(config['base_url'], config['model'], '', missing_key_message=str(exc))
        return run_model_connection_test(config['base_url'], config['model'], api_key)

    @app.post('/platform/mcp/{object_id}/test')
    def test_mcp(object_id: str, request: Request):
        subject = owner(request)
        try:
            config = registry.get(subject, 'mcp', object_id)
        except KeyError as exc:
            raise HTTPException(404, 'MCP 配置不存在或不属于当前用户') from exc
        return run_mcp_connection_test(config)
