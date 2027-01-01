$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$DeployDir = Join-Path $RepoRoot "deploy"

Write-Host "[1/2] Starting Orthanc PACS + MONAI Label Docker Compose stack..." -ForegroundColor Cyan
docker compose -f (Join-Path $DeployDir "docker-compose.yml") up -d

Write-Host "[2/2] Clinical PACS & Active-Learning Endpoints:" -ForegroundColor Green
Write-Host "  - Orthanc PACS & OHIF : http://127.0.0.1:8042/ohif"
Write-Host "  - Orthanc DICOMweb    : http://127.0.0.1:8042/dicom-web"
Write-Host "  - MONAI Label Server  : http://127.0.0.1:8000"
Write-Host ""
Write-Host "Alternative direct Python MONAI Label launch:"
Write-Host "  monailabel start_server --app `"$RepoRoot\monailabel_app`" --studies `"http://127.0.0.1:8042/dicom-web`" --host 0.0.0.0 --port 8000"
