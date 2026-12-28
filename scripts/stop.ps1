Set-Location (Split-Path $PSScriptRoot -Parent)
docker compose down
exit $LASTEXITCODE
