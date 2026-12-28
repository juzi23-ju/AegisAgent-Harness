"""Versioned summaries of saved observations; never runs an experiment implicitly."""
import json
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

from .common import ROOT


def _load(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def load_runtime_summaries(root):
    parent = Path(root) / 'docs' / 'experiments' / 'runtime-matrix'
    result = {}
    for kind, key in (('dag', 'dag_matrix'), ('sse', 'http_sse_matrix')):
        data = _load(parent / kind / 'results.json')
        if not data:
            result[key] = {'available': False}
            continue
        source = f'docs/experiments/runtime-matrix/{kind}/'
        info = data.get('metadata', {})
        summary = {'available': True, 'source': source + 'results.json',
            'raw_source': source + data.get('raw_source', 'raw.jsonl'),
            'generated_at_unix': info.get('generated_at_unix'), 'parameters': info.get('config', {}),
            'runs': data['runs'], 'observational_scope': 'controlled local fixtures; not production statistics'}
        if kind == 'dag':
            summary['all_verified'] = data['all_verified']
            summary['conditions'] = [{field: condition[field] for field in
                ('shape', 'distribution', 'concurrency', 'pairs', 'median_paired_reduction_pct', 'batch', 'dynamic')}
                for condition in data['summaries']]
            summary['note'] = 'Retains every condition, including regressions and serial/uniform controls; no pooled speedup headline.'
        else:
            summary['all_complete'] = data['all_complete']
            summary['conditions'] = data['summaries']
            summary['note'] = 'Actual TCP/HTTP and SQL trace; run samples show median/range, P95 only for event-level delivery samples.'
        result[key] = summary
    return result


def publish_suite(source, destination, *, kind):
    """Verify every observation and archive raw bytes; never replace older evidence."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    result = json.loads((source / 'results.json').read_text(encoding='utf-8'))
    raw_source = source / result['raw_source']
    count = 0
    with raw_source.open(encoding='utf-8') as stream:
        for line in stream:
            observation = json.loads(line)
            count += 1
            if kind == 'dag':
                valid = observation['status'] == 'succeeded' and observation['verified_tasks'] == observation['tasks']
            else:
                valid = all(observation.get(key) for key in ('all_complete', 'text_complete', 'data_complete'))
                valid &= all(observation[key] == 0 for key in ('lost', 'duplicates', 'out_of_order'))
            if not valid:
                raise ValueError('failed benchmark observation; do not publish a selective summary')
    if count != result['runs']:
        raise ValueError('raw observation count does not match summary')
    destination.mkdir(parents=True)
    with raw_source.open('rb') as original, gzip.open(destination / 'raw.jsonl.gz', 'xb') as archived:
        shutil.copyfileobj(original, archived)
    result['raw_source'] = 'raw.jsonl.gz'
    result['publication'] = {'published_at_unix': time.time(), 'raw_observations': count,
        'raw_sha256': hashlib.sha256(raw_source.read_bytes()).hexdigest(),
        'note': 'Raw observations compressed without changing their bytes; original per-case DB/log files retained in workspace logs.'}
    if (source / 'source-snapshot.zip').exists():
        shutil.copyfile(source / 'source-snapshot.zip', destination / 'source-snapshot.zip')
        manifest = json.loads((source / 'complete-source-manifest.json').read_text(encoding='utf-8'))
    else:
        manifest = {'source_sha256': result['metadata']['source_sha256'],
                    'note': 'Measured bytes from current files, or unchanged HEAD bytes when a reporting-only file changed after measurement began.'}
        with zipfile.ZipFile(destination / 'source-snapshot.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, expected in manifest['source_sha256'].items():
                relative = Path(name)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('invalid measured source path')
                path = ROOT / relative
                content = path.read_bytes() if path.exists() else b''
                if hashlib.sha256(content).hexdigest() != expected:
                    content = subprocess.check_output(['git', 'show', 'HEAD:' + relative.as_posix()], cwd=ROOT)
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError('measured source bytes unavailable: ' + name)
                archive.writestr(relative.as_posix(), content)
    with zipfile.ZipFile(destination / 'source-snapshot.zip') as archive:
        for name, expected in manifest['source_sha256'].items():
            if hashlib.sha256(archive.read(Path(name).as_posix())).hexdigest() != expected:
                raise ValueError('source snapshot hash mismatch: ' + name)
    (destination / 'complete-source-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    result['metadata']['complete_source_manifest'] = 'complete-source-manifest.json'
    result['metadata']['source_snapshot'] = 'source-snapshot.zip'
    (destination / 'metadata.json').write_text(json.dumps(result['metadata'], indent=2), encoding='utf-8')
    (destination / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if (source / 'baseline-scheduler.py.txt').exists():
        shutil.copyfile(source / 'baseline-scheduler.py.txt', destination / 'baseline-scheduler.py.txt')
    return result
