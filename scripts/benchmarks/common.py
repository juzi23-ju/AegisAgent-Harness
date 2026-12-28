import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASELINE = 'b1bd99a7736f06d1ed35c188227ca6877311288c'


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def distribution(values):
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'min': None, 'max': None, 'p95': None}
    return {'n': len(values), 'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values), 'p95': percentile(values, .95)}


def summarize_pairs(rows, *, first='batch', second='dynamic', metric='elapsed_seconds'):
    pairs = {}
    for row in rows:
        pair = pairs.setdefault(row['repeat'], {})
        if row['mode'] in pair:
            raise ValueError('duplicate paired observation')
        pair[row['mode']] = row[metric]
    if any(set(pair) != {first, second} for pair in pairs.values()):
        raise ValueError('incomplete pair; never summarize selective successes')
    reductions = [(1 - pair[second] / pair[first]) * 100 for pair in pairs.values()]
    return {'pairs': len(pairs), first: distribution([p[first] for p in pairs.values()]),
            second: distribution([p[second] for p in pairs.values()]),
            'median_paired_reduction_pct': statistics.median(reductions),
            'paired_reductions_pct': reductions,
            'note': 'Paired local workload samples; no population significance or production throughput claim.'}


def metadata(files):
    # HEAD alone cannot identify this uncommitted working tree. Include shared
    # runtime/statistics dependencies, not only the benchmark's immediate files.
    source_files = {ROOT / name for name in files}
    source_files.update(path for folder in ('aegis_agent', 'scripts')
                        for path in (ROOT / folder).rglob('*.py'))
    source_files.update((ROOT / 'tests/test_lightdag.py', ROOT / 'tests/__init__.py'))
    return {'generated_at_unix': time.time(), 'baseline_commit': BASELINE,
        'working_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        'working_tree': 'uncommitted changes; source digests identify measured files',
        'source_sha256': {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(source_files)},
        'environment': {'python': sys.version, 'platform': platform.platform(),
            'packages': {name: importlib.metadata.version(name) for name in ('mcp', 'fastapi', 'uvicorn', 'httpx')},
            'perf_counter_resolution': time.get_clock_info('perf_counter').resolution,
            'process_time_resolution': time.get_clock_info('process_time').resolution}}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
