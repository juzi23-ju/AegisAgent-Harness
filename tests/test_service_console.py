"""Console routes preserve authorization and serve only fixed local assets."""
import pytest
from fastapi.testclient import TestClient
from aegis_agent.service import create_app


def test_console_assets_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv('AEGIS_AUTH_MODE', 'dev')
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    monkeypatch.delenv('AEGIS_SERVICE_TOKENS', raising=False)
    app = create_app(db_path=tmp_path / 'console.db', runner=lambda value, token: value, start=False)
    with TestClient(app) as client:
        page = client.get('/')
        assert page.status_code == 200
        assert 'Harness' in page.text
        assert "default-src 'self'" in page.headers['content-security-policy']
        assert client.get('/console/app.js').status_code == 200
        assert client.get('/console/style.css').status_code == 200
        assert client.get('/console/missing.js').status_code == 404
        first = client.post('/runs', json={'input': '<script>hello</script>'}).json()
        second = client.post('/runs', json={'input': 'second'}).json()
        assert client.get('/runs?limit=1').json()['runs'][0]['id'] == second['id']
        assert client.get('/runs?limit=1&offset=1').json()['runs'][0]['id'] == first['id']
        assert client.get('/runs?limit=0').status_code == 422
        assert client.get('/runs/' + first['id'] + '/approvals').json() == {'approvals': []}
        app.state.service.store.create_approval(first['id'], 'approval-test', request={'tool': 'example'})
        approvals = client.get('/runs/' + first['id'] + '/approvals').json()['approvals']
        assert approvals[0]['approval_id'] == 'approval-test'
        assert approvals[0]['status'] == 'pending'
        assert client.get('/runs/missing/approvals').status_code == 404


def test_console_owner_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv('AEGIS_SERVICE_TOKENS', 'alice:one,bob:two')
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    app = create_app(db_path=tmp_path / 'private.db', runner=lambda value, token: value, start=False)
    with TestClient(app) as client:
        alice = {'Authorization': 'Bearer one'}
        bob = {'Authorization': 'Bearer two'}
        run = client.post('/runs', json={'input': 'private'}, headers=alice).json()
        assert client.get('/').status_code == 200
        assert client.get('/runs').status_code == 401
        assert len(client.get('/runs', headers=alice).json()['runs']) == 1
        assert client.get('/runs', headers=bob).json()['runs'] == []
        assert client.get('/runs/' + run['id'] + '/approvals', headers=bob).status_code == 404
        # Filter by owner before applying pagination, even when another owner
        # creates a newer record.
        client.post('/runs', json={'input': 'bob task'}, headers=bob)
        assert client.get('/runs?limit=1', headers=alice).json()['runs'][0]['id'] == run['id']


def test_console_mode_direct_runs_rejected_without_environment(tmp_path, monkeypatch):
    monkeypatch.delenv('AEGIS_SERVICE_TOKEN', raising=False)
    monkeypatch.delenv('AEGIS_SERVICE_TOKENS', raising=False)
    for name in ('BAILIAN_API_KEY', 'OPENAI_API_KEY', 'AEGIS_MODEL', 'AEGIS_BASE_URL'):
        monkeypatch.delenv(name, raising=False)
    app = create_app(db_path=tmp_path / 'console-direct.db', console_runtime=True, start=False)
    with TestClient(app) as client:
        assert client.get('/').status_code == 200
        response = client.post('/runs', json={'input': 'direct task'})
        assert response.status_code in {409, 422}
        assert '控制台' in response.text
        assert client.get('/runs').json()['runs'] == []
