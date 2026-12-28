"""Platform configuration must drive existing runtime behavior, not mock cards."""
import time
from dataclasses import asdict
import pytest
from fastapi.testclient import TestClient
from aegis_agent.service import create_app
from aegis_agent.result import RunResult


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    monkeypatch.delenv('AEGIS_SERVICE_TOKENS', raising=False)
    for name in ('BAILIAN_API_KEY', 'OPENAI_API_KEY', 'AEGIS_MODEL', 'AEGIS_BASE_URL'):
        monkeypatch.delenv(name, raising=False)
    app = create_app(db_path=tmp_path/'platform.db', console_runtime=True, start=True)
    with TestClient(app) as c:
        yield c


def create_model(client, *, key='fixture-secret', name='fixture-model',
                 model='fixture-model-name', base_url='https://example.com/v1', headers=None):
    response = client.post('/platform/models', json=dict(name=name, model=model, base_url=base_url, api_key=key), headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def create_agent(client, model_id, *, name='fixture-agent', headers=None, **fields):
    payload = dict(name=name, model_id=model_id, **fields)
    response = client.post('/platform/agents', json=payload, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def wait(client, run_id):
    for _ in range(150):
        run = client.get('/runs/'+run_id).json()
        if run['status'] in {'succeeded','failed','cancelled'}:
            return run
        time.sleep(.02)
    pytest.fail('run did not finish')


def test_config_validation_secrets_and_hidden_docs(client):
    for path in ['/docs','/redoc','/openapi.json']:
        assert client.get(path).status_code == 404
    assert '/docs' not in client.get('/').text
    model = client.post('/platform/models',json=dict(name='test',model='test-model',base_url='https://example.com/v1',api_key='do-not-return')).json()
    assert model['has_key'] and 'api_key' not in model
    saved = client.post('/platform/models',json=dict(id=model['id'],name='test',model='test-model',base_url='https://example.com/v1',api_key='')).json()
    assert saved['has_key']
    assert 'do-not-return' not in client.get('/platform/state').text
    invalid = client.post('/platform/models',json=dict(name='invalid',model='bad',base_url='file:///etc/passwd',api_key='secret-error'))
    assert invalid.status_code == 422 and 'secret-error' not in invalid.text
    assert client.post('/platform/agents',json=dict(name='bad',tools=['execute_python_code'])).status_code == 422
    agent = create_agent(client, model['id'], name='valid')
    assert client.post('/platform/workflows',json=dict(name='cycle',steps=[dict(name='a',agent_id=agent['id'],depends_on=['a'])])).status_code == 422
    health = client.get('/platform/state').json()['health']
    assert 'model_key_configured' not in health
    assert health['models_configured'] == 1
    assert health['agents_configured'] == 1


def test_session_checkpoint_fork_replay(client):
    session = client.post('/platform/sessions').json()
    sid = session['session_id']
    checkpoint = client.post(f'/platform/sessions/{sid}/checkpoint')
    assert checkpoint.status_code == 200
    assert client.get(f'/platform/sessions/{sid}').json()['events'][0]['type'] == 'session.checkpointed'
    fork = client.post(f'/platform/sessions/{sid}/fork').json()
    assert fork['session_id'] != sid
    assert fork['metadata']['forked_from'] == sid
    assert client.post(f'/platform/sessions/{sid}/replay').json()['event_count'] == 1


def test_owner_isolation_for_configs_sessions_and_execution(tmp_path, monkeypatch):
    monkeypatch.setenv('AEGIS_SERVICE_TOKENS','alice:one,bob:two')
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN',raising=False)
    app=create_app(db_path=tmp_path/'owners.db',console_runtime=True,start=False)
    with TestClient(app) as c:
        alice={'Authorization':'Bearer one'};bob={'Authorization':'Bearer two'}
        assert c.get('/platform/state').status_code==401
        model=create_model(c, headers=alice)
        a=create_agent(c, model['id'], name='private', headers=alice)
        bob_state=c.get('/platform/state',headers=bob).json()
        assert bob_state['agents']==[]
        assert bob_state['health']['models_configured']==0
        assert bob_state['health']['agents_configured']==0
        alice_health=c.get('/platform/state',headers=alice).json()['health']
        assert alice_health['models_configured']==1
        assert alice_health['agents_configured']==1
        assert c.post('/platform/agents',json={'id':a['id'],'name':'hijack'},headers=bob).status_code==404
        session=c.post('/platform/sessions',headers=alice).json()
        assert c.get('/platform/sessions/'+session['session_id'],headers=bob).status_code==404
        assert c.post('/platform/execute',json={'query':'x','agent_id':a['id'],'idempotency_key':'same'},headers=bob).status_code==404


class FakeAgent:
    def __init__(self): self.calls=[]
    def run(self,query,**kwargs):
        self.calls.append((query,kwargs))
        return RunResult(content='42',trace=[{'type':'run_end','data':{}}])


def test_agent_workflow_evaluation_use_real_adapters(client,monkeypatch):
    from aegis_agent.service.console import ConsoleRuntime
    fake=FakeAgent()
    monkeypatch.setattr(ConsoleRuntime,'make_agent',lambda self,owner,agent_id,token:(fake,dict(max_retry=3,skills=[])))
    model=create_model(client)
    agent=create_agent(client,model['id'],name='adapter-agent')
    def execute(**kwargs):
        payload=dict(query='17+25',idempotency_key=str(time.time_ns()),**kwargs)
        response=client.post('/platform/execute',json=payload)
        assert response.status_code==202,response.text
        result=wait(client,response.json()['id'])
        assert result['status']=='succeeded',result
        return result
    assert execute(agent_id=agent['id'])['result']['content']=='42'
    flow=client.post('/platform/workflows',json={'name':'two agents','steps':[{'name':'first','agent_id':agent['id']},{'name':'second','agent_id':agent['id'],'depends_on':['first']}]}).json()
    result=execute(mode='workflow',workflow_id=flow['id'])
    assert len(result['result']['steps'])==2
    assert '42' in fake.calls[-1][0]
    evaluation=client.post('/platform/evaluations',json={'name':'regression','agent_id':agent['id'],'cases':[{'name':'pass','query':'q','expected':'42'},{'name':'fail','query':'q','expected':'99'}]}).json()
    report=execute(mode='evaluation',evaluation_id=evaluation['id'])['result']
    assert report['passed']==1 and report['failed']==1
    assert all(k in fake.calls[0][1] for k in ['trace','result_format','cancellation_token'])


def test_runtime_constructs_actual_agent_and_budget(client):
    from aegis_agent.cancellation import CancellationToken
    model=create_model(client)
    agent_config=create_agent(client,model['id'],name='Configured',tools=['safe_expression'],instructions='system instruction',model_calls=7,tokens=1000)
    runtime=client.app.state.service.runner
    agent,config=runtime.make_agent('local-dev',agent_config['id'],CancellationToken(run_id='fixture'))
    assert agent.name=='Configured'
    assert 'safe_expression' in agent.tool_registry.function_mappings
    assert config['model_calls']==7
    assert agent.runtime.budget.limits.model_calls==7


def test_memory_and_approval_owner_projection(client, monkeypatch):
    from aegis_agent.service.console import ConsoleMemory
    from aegis_agent.service.runner import AegisAgentRunner
    monkeypatch.setattr(AegisAgentRunner, '_create_agent', lambda self: FakeAgent())
    client.post('/platform/memory',json={'name':'preference','content':'user prefers Chinese'})
    runtime=client.app.state.service.runner
    memory=ConsoleMemory(runtime.registry,'local-dev')
    assert memory.retrieve('Chinese','local-dev')['results'][0]['memory']=='user prefers Chinese'
    record=client.app.state.service.submit('pending fixture',owner='local-dev')
    client.app.state.service.store.create_approval(record.id,'fixture-approval',request={'tool':'external'})
    assert client.get('/platform/approvals').json()['approvals'][0]['approval_id']=='fixture-approval'


def test_execute_requires_agent_and_does_not_create_run(client):
    assert client.get('/runs').json()['runs'] == []
    response = client.post('/platform/execute', json={'query':'x','idempotency_key':'no-agent'})
    assert response.status_code == 422
    assert '请先在「模型连接」添加模型连接，并为 Agent 绑定模型' in response.text
    assert client.get('/runs').json()['runs'] == []


def test_save_validation_requires_model_and_agent_bindings(client):
    assert client.post('/platform/agents', json={'name':'unbound'}).status_code == 422
    assert client.post('/platform/agents', json={'name':'unknown-model','model_id':'missing'}).status_code == 422
    model = client.post('/platform/models', json=dict(name='no-key', model='m', base_url='https://example.com/v1', api_key='')).json()
    assert model['has_key'] is False
    assert client.post('/platform/agents', json={'name':'bound','model_id':model['id']}).status_code == 200
    assert client.post('/platform/workflows', json={'name':'missing-agent','steps':[{'name':'step'}]}).status_code == 422
    assert client.post('/platform/workflows', json={'name':'unknown-agent','steps':[{'name':'step','agent_id':'missing'}]}).status_code == 422
    assert client.post('/platform/evaluations', json={'name':'missing-agent','cases':[{'name':'case','query':'q'}]}).status_code == 422
    assert client.post('/platform/evaluations', json={'name':'unknown-agent','agent_id':'missing','cases':[{'name':'case','query':'q'}]}).status_code == 422


def test_execute_rejects_model_without_key(client):
    model = client.post('/platform/models', json=dict(name='keyless', model='m', base_url='https://example.com/v1', api_key='')).json()
    agent = create_agent(client, model['id'], name='keyless-agent')
    response = client.post('/platform/execute', json={'query':'x','agent_id':agent['id'],'idempotency_key':'keyless-run'})
    assert response.status_code == 422
    assert '请先在「模型连接」添加模型连接，并为 Agent 绑定模型' in response.text
    assert client.get('/runs').json()['runs'] == []


def test_legacy_unbound_agent_blocked_until_edit_binds_model(client, monkeypatch):
    from aegis_agent.service.console import AgentConfig, ConsoleRuntime
    registry = client.app.state.service.runner.registry
    registry.put('local-dev', 'agents', AgentConfig(name='legacy').model_dump(), 'legacy-agent')
    registry.put('local-dev', 'workflows', {'name':'legacy-flow','steps':[{'name':'step','agent_id':'legacy-agent','depends_on':[],'instruction':'','max_retry':1}]}, 'legacy-flow')
    registry.put('local-dev', 'evaluations', {'name':'legacy-eval','agent_id':'legacy-agent','cases':[{'name':'case','query':'q','expected':'','expected_tools':[],'forbidden_tools':[]}]}, 'legacy-eval')
    assert client.get('/platform/state').json()['agents'][0]['id'] == 'legacy-agent'
    assert client.get('/runs').json()['runs'] == []
    for payload in [
        {'query':'x','agent_id':'legacy-agent','idempotency_key':'legacy-agent-run'},
        {'query':'x','mode':'workflow','workflow_id':'legacy-flow','idempotency_key':'legacy-flow-run'},
        {'mode':'evaluation','evaluation_id':'legacy-eval','idempotency_key':'legacy-eval-run'},
    ]:
        response = client.post('/platform/execute', json=payload)
        assert response.status_code == 422, response.text
        assert '请先在「模型连接」添加模型连接，并为 Agent 绑定模型' in response.text
        assert client.get('/runs').json()['runs'] == []
    model = create_model(client)
    updated = client.post('/platform/agents', json=dict(id='legacy-agent', name='legacy', model_id=model['id']))
    assert updated.status_code == 200, updated.text
    assert updated.json()['model_id'] == model['id']
    fake = FakeAgent()
    monkeypatch.setattr(ConsoleRuntime, 'make_agent', lambda self, owner, agent_id, token: (fake, dict(max_retry=3, skills=[])))
    response = client.post('/platform/execute', json={'query':'x','agent_id':'legacy-agent','idempotency_key':'legacy-agent-ready'})
    assert response.status_code == 202, response.text
    assert wait(client, response.json()['id'])['status'] == 'succeeded'


def test_state_health_counts_configured_models_and_agents(client, monkeypatch):
    monkeypatch.setenv('BAILIAN_API_KEY', 'env-key')
    model = create_model(client, key='model-key', name='with-key')
    client.post('/platform/models', json=dict(name='without-key', model='m', base_url='https://example.com/v1', api_key=''))
    create_agent(client, model['id'], name='one')
    health = client.get('/platform/state').json()['health']
    assert 'model_key_configured' not in health
    assert health['models_configured'] == 1
    assert health['agents_configured'] == 1


def test_model_environment_variables_are_ignored(client, monkeypatch):
    monkeypatch.setenv('BAILIAN_API_KEY', 'env-bailian-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'env-openai-key')
    monkeypatch.setenv('AEGIS_MODEL', 'env-model-name')
    monkeypatch.setenv('AEGIS_BASE_URL', 'https://env.example.com/v1')
    model = create_model(client, key='config-secret-key', name='configured', model='config-model-name', base_url='https://config.example.com/v1')
    agent = create_agent(client, model['id'], name='configured-agent')
    captured = {}
    class CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)
    monkeypatch.setattr('aegis_agent.core.AegisAgent', CapturingAgent)
    from aegis_agent.cancellation import CancellationToken
    runtime = client.app.state.service.runner
    built, config = runtime.make_agent('local-dev', agent['id'], CancellationToken(run_id='fixture'))
    assert isinstance(built, CapturingAgent)
    assert config['model_id'] == model['id']
    assert captured['model'] == 'config-model-name'
    assert captured['base_url'] == 'https://config.example.com/v1'
    assert captured['api_key'] == 'config-secret-key'
    assert 'env-model-name' not in captured.values()
    assert 'env-bailian-key' not in captured.values()
    assert 'env-openai-key' not in captured.values()
    assert 'https://env.example.com/v1' not in captured.values()
    state = client.get('/platform/state').text
    assert 'config-secret-key' not in state
    assert 'env-bailian-key' not in state
    assert 'env-openai-key' not in state


def test_bailian_environment_key_is_opt_in_and_never_stored(client, monkeypatch):
    from aegis_agent.cancellation import CancellationToken
    from aegis_agent.service import console as console_module

    model = create_model(client, key='previous-manual-key', base_url=console_module.BAILIAN_BASE_URL)
    update = dict(id=model['id'], name=model['name'], model=model['model'],
                  base_url=console_module.BAILIAN_BASE_URL, api_key_source='bailian_env')
    assert client.post('/platform/models', json=dict(update, base_url='https://example.com/v1')).status_code == 422

    monkeypatch.delenv('BAILIAN_API_KEY', raising=False)
    saved = client.post('/platform/models', json=update)
    assert saved.status_code == 200
    assert not saved.json()['has_key']
    test_url = f"/platform/models/{model['id']}/test"
    assert 'BAILIAN_API_KEY' in client.post(test_url).json()['message']

    monkeypatch.setenv('BAILIAN_API_KEY', 'server-only-test-key')
    captured = {}

    def fetch_models(url, key, timeout):
        captured['probe'] = (url, key)
        return 200, [model['model']]

    monkeypatch.setattr(console_module, 'fetch_model_ids', fetch_models)
    probe = client.post(test_url)
    assert probe.json()['model_found']
    assert 'server-only-test-key' not in probe.text
    assert captured['probe'] == (console_module.BAILIAN_BASE_URL, 'server-only-test-key')

    runtime = client.app.state.service.runner
    persisted = runtime.registry.get('local-dev', 'models', model['id'])
    assert persisted['api_key'] == ''
    assert persisted['api_key_source'] == 'env'
    assert persisted['api_key_env'] == 'BAILIAN_API_KEY'
    state = client.get('/platform/state')
    assert 'server-only-test-key' not in state.text
    assert next(item for item in state.json()['models'] if item['id'] == model['id'])['has_key']

    agent = create_agent(client, model['id'])
    monkeypatch.setattr('aegis_agent.core.AegisAgent', lambda **kwargs: captured.update(kwargs))
    runtime.make_agent('local-dev', agent['id'], CancellationToken(run_id='fixture'))
    assert captured['api_key'] == 'server-only-test-key'


def test_model_key_variable_discovery_and_selection(client, monkeypatch):
    monkeypatch.setenv('BAILIAN_API_KEY', 'bailian-example-value')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'deepseek-example-value')
    monkeypatch.setenv('custom_llm', 'custom-example-value')
    monkeypatch.setenv('UNRELATED_API_KEY', 'unrelated-example-value')
    monkeypatch.setenv('AEGIS_MODEL_KEY_ENDPOINTS', '{"custom_llm":"https://provider.example/v1/"}')
    response = client.get('/platform/state')
    variables = {entry['name'].upper(): entry['base_url'] for entry in response.json()['model_key_variables']}
    assert variables['BAILIAN_API_KEY'] == 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    assert variables['DEEPSEEK_API_KEY'] == 'https://api.deepseek.com'
    assert variables['CUSTOM_LLM'] == 'https://provider.example/v1'
    assert variables['UNRELATED_API_KEY'] is None
    assert 'example-value' not in response.text

    model = dict(name='Custom provider', model='demo', api_key_source='env',
                 api_key_env='custom_llm', base_url=variables['CUSTOM_LLM'])
    saved = client.post('/platform/models', json=model)
    assert saved.status_code == 200 and saved.json()['has_key']
    assert saved.json()['api_key_env'] == 'custom_llm'
    assert 'custom-example-value' not in saved.text
    assert client.post('/platform/models', json=dict(model, api_key_env='UNRELATED_API_KEY')).status_code == 422
    assert client.post('/platform/models', json=dict(model, base_url=variables['DEEPSEEK_API_KEY'])).status_code == 422


def test_delete_all_six_config_kinds(client):
    created = {}
    created['memory'] = client.post('/platform/memory', json={'name': 'note', 'content': 'remember me'}).json()
    created['models'] = create_model(client, name='standalone-model', model='standalone-model-name')
    created['mcp'] = client.post('/platform/mcp', json={'name': 'standalone-mcp', 'url': 'https://mcp.example.com/mcp', 'api_key': 'mcp-delete-secret'}).json()
    bound_model = create_model(client, name='bound-model', model='bound-model-name')
    agent = create_agent(client, bound_model['id'], name='bound-agent')
    created['agents'] = agent
    created['workflows'] = client.post('/platform/workflows', json={'name': 'flow', 'steps': [{'name': 'step', 'agent_id': agent['id']}]}).json()
    created['evaluations'] = client.post('/platform/evaluations', json={'name': 'eval', 'agent_id': agent['id'], 'cases': [{'name': 'case', 'query': 'q'}]}).json()
    for kind in ['memory', 'mcp', 'workflows', 'evaluations', 'agents', 'models']:
        object_id = created[kind]['id']
        response = client.delete(f'/platform/{kind}/{object_id}')
        assert response.status_code == 200, response.text
        assert response.json() == {'deleted': True, 'kind': kind, 'id': object_id}
        state = client.get('/platform/state').json()
        assert all(item['id'] != object_id for item in state[kind])
        assert client.delete(f'/platform/{kind}/{object_id}').status_code == 404


def test_delete_missing_config_and_unknown_kind_404(client):
    for kind in ['models', 'agents', 'mcp', 'workflows', 'evaluations', 'memory']:
        response = client.delete(f'/platform/{kind}/missing-id')
        assert response.status_code == 404, response.text
    assert client.delete('/platform/unknown/anything').status_code == 404


def test_delete_respects_owner_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv('AEGIS_SERVICE_TOKENS', 'alice:one,bob:two')
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    app = create_app(db_path=tmp_path / 'delete-owners.db', console_runtime=True, start=False)
    with TestClient(app) as c:
        alice = {'Authorization': 'Bearer one'}
        bob = {'Authorization': 'Bearer two'}
        model = create_model(c, headers=alice, name='alice-model')
        agent = create_agent(c, model['id'], name='alice-agent', headers=alice)
        assert c.delete(f"/platform/agents/{agent['id']}", headers=bob).status_code == 404
        assert c.delete(f"/platform/models/{model['id']}", headers=bob).status_code == 404
        alice_state = c.get('/platform/state', headers=alice).json()
        assert [item['id'] for item in alice_state['models']] == [model['id']]
        assert [item['id'] for item in alice_state['agents']] == [agent['id']]
        bob_state = c.get('/platform/state', headers=bob).json()
        assert bob_state['models'] == [] and bob_state['agents'] == []
        assert c.delete(f"/platform/agents/{agent['id']}", headers=alice).status_code == 200
        assert c.delete(f"/platform/models/{model['id']}", headers=alice).status_code == 200


def test_delete_reference_protection_and_unblock(client):
    model = create_model(client, key='reference-secret', name='protected-model', model='protected-model-name')
    replacement = create_model(client, name='replacement-model', model='replacement-model-name')
    agent = create_agent(client, model['id'], name='referencing-agent')
    response = client.delete(f"/platform/models/{model['id']}")
    assert response.status_code == 409
    assert 'referencing-agent' in response.json()['detail']
    assert 'reference-secret' not in response.text
    assert any(item['id'] == model['id'] for item in client.get('/platform/state').json()['models'])
    updated = client.post('/platform/agents', json={'id': agent['id'], 'name': agent['name'], 'model_id': replacement['id']})
    assert updated.status_code == 200, updated.text
    assert client.delete(f"/platform/models/{model['id']}").status_code == 200
    flow = client.post('/platform/workflows', json={'name': 'holding-flow', 'steps': [{'name': 'step', 'agent_id': agent['id']}]}).json()
    evaluation = client.post('/platform/evaluations', json={'name': 'holding-eval', 'agent_id': agent['id'], 'cases': [{'name': 'case', 'query': 'q'}]}).json()
    response = client.delete(f"/platform/agents/{agent['id']}")
    assert response.status_code == 409
    assert 'holding-flow' in response.json()['detail'] and 'holding-eval' in response.json()['detail']
    assert client.delete(f"/platform/workflows/{flow['id']}").status_code == 200
    assert client.delete(f"/platform/agents/{agent['id']}").status_code == 409
    assert client.delete(f"/platform/evaluations/{evaluation['id']}").status_code == 200
    assert client.delete(f"/platform/agents/{agent['id']}").status_code == 200
    mcp = client.post('/platform/mcp', json={'name': 'protected-mcp', 'url': 'https://mcp.example.com/mcp', 'api_key': 'mcp-reference-secret'}).json()
    mcp_agent = create_agent(client, replacement['id'], name='mcp-using-agent', mcp_ids=[mcp['id']])
    response = client.delete(f"/platform/mcp/{mcp['id']}")
    assert response.status_code == 409
    assert 'mcp-using-agent' in response.json()['detail']
    assert 'mcp-reference-secret' not in response.text
    assert any(item['id'] == mcp['id'] for item in client.get('/platform/state').json()['mcp'])
    updated = client.post('/platform/agents', json={'id': mcp_agent['id'], 'name': mcp_agent['name'], 'model_id': replacement['id'], 'mcp_ids': []})
    assert updated.status_code == 200, updated.text
    assert client.delete(f"/platform/mcp/{mcp['id']}").status_code == 200


def test_model_connection_test_results_and_no_key_leak(client, monkeypatch):
    from aegis_agent.service import console as console_module
    model = create_model(client, key='model-test-secret', name='probe-model', model='probe-target', base_url='https://example.com/v1/')
    calls = {}
    def fake_success(base_url, api_key, timeout=10):
        calls['args'] = (base_url, api_key, timeout)
        return 200, ['other-model', 'probe-target']
    monkeypatch.setattr(console_module, 'fetch_model_ids', fake_success)
    response = client.post(f"/platform/models/{model['id']}/test")
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {'ok', 'status', 'model_found', 'models_count', 'message'}
    assert data['ok'] is True and data['status'] == 200
    assert data['model_found'] is True and data['models_count'] == 2
    assert 'probe-target' in data['message']
    assert 'model-test-secret' not in response.text
    assert calls['args'] == ('https://example.com/v1/', 'model-test-secret', 10)
    monkeypatch.setattr(console_module, 'fetch_model_ids', lambda base_url, api_key, timeout=10: (200, ['other-model']))
    response = client.post(f"/platform/models/{model['id']}/test")
    data = response.json()
    assert data['ok'] is True and data['status'] == 200
    assert data['model_found'] is False and data['models_count'] == 1
    assert 'model-test-secret' not in response.text
    monkeypatch.setattr(console_module, 'fetch_model_ids', lambda base_url, api_key, timeout=10: (401, None))
    response = client.post(f"/platform/models/{model['id']}/test")
    data = response.json()
    assert data['ok'] is False and data['status'] == 401
    assert data['model_found'] is False and data['models_count'] is None
    assert 'model-test-secret' not in response.text
    def fake_fail(base_url, api_key, timeout=10):
        raise ConnectionError('connect failed Bearer model-test-secret')
    monkeypatch.setattr(console_module, 'fetch_model_ids', fake_fail)
    response = client.post(f"/platform/models/{model['id']}/test")
    data = response.json()
    assert data['ok'] is False and data['status'] is None
    assert data['model_found'] is False and data['models_count'] is None
    assert 'model-test-secret' not in response.text
    assert client.post('/platform/models/not-there/test').status_code == 404
    keyless = create_model(client, key='', name='keyless-model')
    def no_network(*args, **kwargs):
        raise AssertionError('network must not be called without api key')
    monkeypatch.setattr(console_module, 'fetch_model_ids', no_network)
    response = client.post(f"/platform/models/{keyless['id']}/test")
    data = response.json()
    assert data['ok'] is False and data['status'] is None
    assert data['model_found'] is False and data['models_count'] is None
    assert 'Key' in data['message'] or '密钥' in data['message']


def test_model_probe_builds_models_url_and_bearer_header(monkeypatch):
    from aegis_agent.service import console as console_module
    captured = {}
    def fake_http(url, headers, timeout=10):
        captured.update(url=url, headers=headers, timeout=timeout)
        return 200, {'data': [{'id': 'm1'}]}
    monkeypatch.setattr(console_module, 'http_get_json', fake_http)
    status, ids = console_module.fetch_model_ids('https://example.com/v1///', 'probe-key', timeout=10)
    assert captured['url'] == 'https://example.com/v1/models'
    assert captured['headers']['Authorization'] == 'Bearer probe-key'
    assert status == 200 and ids == ['m1']


def test_mcp_tool_discovery_test_success_and_sanitized_failure(client, monkeypatch):
    from types import SimpleNamespace
    from aegis_agent.service import console as console_module
    mcp = client.post('/platform/mcp', json={'name': 'probe-mcp', 'url': 'https://mcp.example.com/mcp', 'api_key': 'mcp-probe-secret'}).json()
    captured = {}
    def fake_discover(config, timeout=20):
        captured.update(config=config, timeout=timeout)
        return [SimpleNamespace(name='search_docs', description='搜索文档'), SimpleNamespace(name='fetch_page', description='')]
    monkeypatch.setattr(console_module, 'discover_mcp_tools', fake_discover)
    response = client.post(f"/platform/mcp/{mcp['id']}/test")
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {'ok', 'tools', 'count', 'message'}
    assert data['ok'] is True and data['count'] == 2
    assert data['tools'] == [{'name': 'search_docs', 'description': '搜索文档'}, {'name': 'fetch_page', 'description': ''}]
    assert 'mcp-probe-secret' not in response.text
    assert captured['config']['url'] == 'https://mcp.example.com/mcp'
    assert captured['config']['headers']['Authorization'] == 'Bearer mcp-probe-secret'
    assert captured['timeout'] == 20
    def fake_fail(config, timeout=20):
        raise RuntimeError('boom Bearer mcp-probe-secret\nTraceback (most recent call last): ...')
    monkeypatch.setattr(console_module, 'discover_mcp_tools', fake_fail)
    response = client.post(f"/platform/mcp/{mcp['id']}/test")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['ok'] is False and data['tools'] == [] and data['count'] == 0
    assert 'mcp-probe-secret' not in response.text
    assert 'Traceback' not in response.text
    assert data['message']
    assert client.post('/platform/mcp/missing-mcp/test').status_code == 404


def test_runtime_injects_console_memory_and_selected_skills(client):
    from pathlib import Path
    from aegis_agent.cancellation import CancellationToken
    from aegis_agent.service.console import ConsoleMemory
    client.post('/platform/memory', json={'name': 'preference', 'content': '用户偏好中文回答'})
    skills = client.get('/platform/state').json()['skills']
    assert skills, 'console fixture requires at least one discoverable skill'
    selected = skills[0]['id']
    model = create_model(client)
    agent_config = create_agent(client, model['id'], name='inject-agent', memory=True, skills=[selected])
    runtime = client.app.state.service.runner
    agent, _ = runtime.make_agent('local-dev', agent_config['id'], CancellationToken(run_id='fixture-memory'))
    memory = getattr(agent, 'memory', None)
    if not isinstance(memory, ConsoleMemory):
        memory = next((value for value in vars(agent).values() if isinstance(value, ConsoleMemory)), None)
    assert isinstance(memory, ConsoleMemory)
    results = memory.retrieve('中文', 'local-dev')['results']
    assert results and results[0]['memory'] == '用户偏好中文回答'
    assert getattr(agent, 'skill_manager', None) is not None
    assert len(agent.skill_manager.skills) == 1
    assert {Path(skill.path).name for skill in agent.skill_manager.skills.values()} == {selected}


def test_session_continuation_passes_session_id_and_persists_events(client, monkeypatch):
    from aegis_agent.service.console import ConsoleRuntime
    registry = client.app.state.service.runner.registry
    class PersistingFakeAgent:
        def __init__(self):
            self.calls = []
        def run(self, query, **kwargs):
            self.calls.append((query, kwargs))
            session_id = kwargs.get('session_id')
            if session_id:
                store = registry.session_store('local-dev')
                session = store.get(session_id)
                session.checkpoint(label='fake agent turn')
                store.save(session)
            return RunResult(content='ok', trace=[{'type': 'run_end', 'data': {}}])
    fake = PersistingFakeAgent()
    monkeypatch.setattr(ConsoleRuntime, 'make_agent', lambda self, owner, agent_id, token: (fake, dict(max_retry=3, skills=[])))
    model = create_model(client)
    agent = create_agent(client, model['id'], name='session-agent')
    session = client.post('/platform/sessions').json()
    session_id = session['session_id']
    for index in range(2):
        response = client.post('/platform/execute', json={'query': f'turn {index}', 'agent_id': agent['id'], 'session_id': session_id, 'idempotency_key': f'session-turn-{index}'})
        assert response.status_code == 202, response.text
        assert wait(client, response.json()['id'])['status'] == 'succeeded'
    assert len(fake.calls) == 2
    assert [call[0] for call in fake.calls] == ['turn 0', 'turn 1']
    assert all(call[1]['session_id'] == session_id for call in fake.calls)
    detail = client.get('/platform/sessions/' + session_id).json()
    assert len(detail['events']) == 2
    assert all(event['type'] == 'session.checkpointed' for event in detail['events'])
    assert client.post(f'/platform/sessions/{session_id}/replay').json()['event_count'] == 2
