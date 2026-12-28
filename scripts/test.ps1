# Test entry (Windows). Windows note: persistent/research tests need fcntl (Unix) and are excluded.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = (Get-Location).Path
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --ignore=tests/research --ignore=tests/test_v012_job_monitor.py --ignore=tests/test_v013_job_convergence.py --ignore=tests/test_v013_jobs.py @args
