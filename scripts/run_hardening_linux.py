"""Read-only source mount -> private Linux scratch copy, evidence outside container."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('--baseline', action='store_true')
args = parser.parse_args()
root = Path(tempfile.mkdtemp(prefix='harness-linux-'))
if args.baseline:
    with zipfile.ZipFile('/evidence/hardening-baseline.zip') as archive:
        archive.extractall(root)
else:
    source = Path('/source')
    for name in ('aegis_agent', 'tests', 'scripts', 'example', 'skills', 'mcp', '.github', 'docs'):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', 'artifacts'))
    for name in ('pyproject.toml', 'README.md', 'poetry.lock', 'requirements.txt', 'Dockerfile', '.env.example'):
        shutil.copy2(source / name, root / name)
env = dict(os.environ, PYTHONPATH=str(root), LANGFUSE_TRACING_ENABLED='false')
label = 'baseline' if args.baseline else 'current'
with open('/evidence/linux-' + label + '.log', 'w') as log:
    result = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '--ignore=tests/e2e',
        '--ignore=tests/research', '--ignore=tests/integration', '-q', '-p', 'no:cacheprovider',
        '--deselect=tests/test_v013_execution.py::test_research_cannot_ignore_docker_only_requirements',
        '--tb=short', '--junitxml=/evidence/linux-' + label + '.xml'], cwd=root, env=env,
        stdout=log, stderr=subprocess.STDOUT, timeout=600)
print(Path('/evidence/linux-' + label + '.log').read_text()[-6000:])
raise SystemExit(result.returncode)
