$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Get-Command docker -ErrorAction SilentlyContinue) {
    docker compose up --build -d
    if ($LASTEXITCODE -ne 0) { throw "Docker startup failed. Use start-console.bat for local execution." }
    docker compose port aegis-agent 8000
} else {
    & .venv/Scripts/python.exe scripts/serve_console.py
}
