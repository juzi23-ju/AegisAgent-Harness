import asyncio
from pathlib import Path

import pytest

from scripts.benchmarks.common import percentile, summarize_pairs
from scripts.benchmarks.dag_matrix import workload, measure


def test_percentiles_and_pair_summary_preserve_regressions():
    assert percentile([1, 2, 3, 4, 5], .95) == pytest.approx(4.8)
    result = summarize_pairs([
        {'repeat': 0, 'mode': 'batch', 'elapsed_seconds': 1},
        {'repeat': 0, 'mode': 'dynamic', 'elapsed_seconds': 2},
        {'repeat': 1, 'mode': 'batch', 'elapsed_seconds': 1},
        {'repeat': 1, 'mode': 'dynamic', 'elapsed_seconds': 1},
    ])
    assert result['pairs'] == 2
    assert result['median_paired_reduction_pct'] == -50
    with pytest.raises(ValueError, match='pair'):
        summarize_pairs([{'repeat': 0, 'mode': 'batch', 'elapsed_seconds': 1}])


@pytest.mark.parametrize('shape', ['chain', 'wide', 'fork_join', 'skewed_branches', 'tree', 'layered'])
@pytest.mark.parametrize('distribution', ['uniform', 'heavy_tail'])
def test_graphs_are_deterministic_and_acyclic(shape, distribution):
    first = workload(shape, distribution, seed=42)
    assert first == workload(shape, distribution, seed=42)
    seen = set()
    for task in first:
        assert task['duration_seconds'] > 0
        assert set(task['depends_on']) <= seen
        seen.add(task['id'])
    assert len(seen) == len(first)
    if shape == 'wide':
        assert all(not t['depends_on'] for t in first)
    if shape == 'chain':
        assert sum(len(t['depends_on']) for t in first) == len(first) - 1


def test_dag_records_verification_based_ready_time(tmp_path):
    from aegis_agent.dag import LightDAG
    tasks = [{'id': 'parent', 'depends_on': [], 'duration_seconds': .005},
             {'id': 'child', 'depends_on': ['parent'], 'duration_seconds': .005}]
    result = asyncio.run(measure(LightDAG, tmp_path, tasks, concurrency=2))
    assert result['status'] == 'succeeded'
    assert result['verified_tasks'] == 2
    intervals = {v['task']: v for v in result['intervals']}
    assert intervals['child']['ready_seconds'] == intervals['parent']['verified_seconds']
    assert intervals['child']['start_seconds'] >= intervals['child']['ready_seconds']
    assert result['ready_to_start_ms']['p95'] >= 0


def test_sse_parser_handles_split_multiline_unicode_and_comments():
    from scripts.benchmarks.http_sse import SSEParser
    parser = SSEParser()
    raw = 'id: 7\r\nevent: custom.tick\r\ndata: {"payload":\r\ndata: {"text":"好"}}\r\n\r\n: heartbeat\r\n\r\n'.encode()
    frames = []
    for byte in raw:
        frames.extend(parser.feed(bytes([byte])))
    assert frames == [{'seq': 7, 'type': 'custom.tick', 'data': {'payload': {'text': '好'}}}]


def test_real_http_sse_commit_delivery_and_reconnect(tmp_path):
    from scripts.benchmarks.http_sse import run_case
    record = asyncio.run(run_case(tmp_path, scenario='recovery', clients=2, mode='notify_raw',
                                  idle_seconds=.1, events=8))
    assert record['all_complete'] is True
    assert record['lost'] == record['duplicates'] == record['out_of_order'] == 0
    assert record['actual_http_requests'] >= 4
    assert record['delivery_ms']['n'] > 0
    assert record['delivery_ms']['min'] >= 0


def test_real_http_sse_aggregation_preserves_characters_and_terminal(tmp_path):
    from scripts.benchmarks.http_sse import run_case
    record = asyncio.run(run_case(tmp_path, scenario='tokens', clients=2, mode='notify_aggregate',
                                  idle_seconds=.1, events=24))
    assert record['all_complete'] is True
    assert record['text_complete'] is True
    assert record['committed_token_events'] < 24
    assert record['first_token_ms']['n'] == 2


def test_failed_dag_observation_is_saved_before_abort(tmp_path, monkeypatch):
    import json
    from scripts.benchmarks import dag_matrix
    async def failed(*args, **kwargs):
        return {'status': 'failed', 'verified_tasks': 0, 'tasks': 24, 'elapsed_seconds': .01}
    monkeypatch.setattr(dag_matrix, 'measure', failed)
    monkeypatch.setattr(dag_matrix, 'old_scheduler', lambda: (object, '# baseline fixture'))
    monkeypatch.setattr(dag_matrix, 'metadata', lambda _: {'source': 'failure fixture'})
    output = tmp_path / 'failed'
    with pytest.raises(RuntimeError, match='correctness'):
        asyncio.run(dag_matrix.run_matrix(output, shapes=('wide',), distributions=('uniform',), concurrency=(1,), repeats=1))
    rows = [json.loads(line) for line in (output / 'raw.jsonl').read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]['status'] == 'failed'
    assert rows[0]['workload']


def test_source_manifest_includes_shared_modified_dependencies(monkeypatch):
    from scripts.benchmarks.common import metadata, subprocess, platform
    monkeypatch.setattr(subprocess, 'check_output', lambda *args, **kwargs: b'source-snapshot-fixture')
    monkeypatch.setattr(platform, 'platform', lambda: 'source-only-test-fixture')
    info = metadata(['scripts/benchmarks/http_sse.py'])
    assert {'scripts/benchmarks/common.py', 'aegis_agent/sqlite_retry.py',
            'aegis_agent/service/execution.py'} <= set(info['source_sha256'])


def test_publishing_keeps_raw_bytes_and_refuses_failed_or_existing_outputs(tmp_path):
    import gzip
    import json
    from scripts.benchmarks.reporting import publish_suite
    source = tmp_path / 'source'
    source.mkdir()
    original = b'{"status":"succeeded","verified_tasks":1,"tasks":1}\n'
    (source / 'raw.jsonl').write_bytes(original)
    (source / 'results.json').write_text(json.dumps({'runs': 1, 'all_verified': True,
        'raw_source': 'raw.jsonl', 'metadata': {'source_sha256': {}}, 'summaries': []}))
    destination = tmp_path / 'published'
    publish_suite(source, destination, kind='dag')
    assert gzip.decompress((destination / 'raw.jsonl.gz').read_bytes()) == original
    assert json.loads((destination / 'results.json').read_text())['raw_source'] == 'raw.jsonl.gz'
    with pytest.raises(FileExistsError):
        publish_suite(source, destination, kind='dag')
    (source / 'raw.jsonl').write_text('{"status":"failed","verified_tasks":0,"tasks":1}\n')
    with pytest.raises(ValueError, match='failed'):
        publish_suite(source, tmp_path / 'bad', kind='dag')
