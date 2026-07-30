<#
.SYNOPSIS
    Start the GLM-OCR API.

.DESCRIPTION
    Host and port come from .env / config/settings.json, so this script takes no
    networking arguments - change the config, not the command line.

.EXAMPLE
    .\scripts\run_api.ps1
    .\scripts\run_api.ps1 -Reload      # development: restart on file changes
#>
[CmdletBinding()]
param(
    # Watch for source changes. Never use this in production: the reloader
    # respawns the process, which means reloading 3.6 GB of weights each time.
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$venvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "No venv found. Run .\scripts\install.ps1 first."
}

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Write-Host "No .env found - falling back to config\settings.json defaults." -ForegroundColor Yellow
}

# Read host/port back out of the settings layer so the banner cannot drift from
# what the service actually binds to.
$binding = & $venvPython -c "from app.core.config import get_settings; s = get_settings(); print(f'{s.host}:{s.port}')"
if ($LASTEXITCODE -ne 0) { throw "Could not load settings; see the error above." }

Write-Host "GLM-OCR API on http://$binding" -ForegroundColor Green
Write-Host "  docs   http://$binding/docs"
Write-Host "  health http://$binding/health"
Write-Host "Ctrl+C to stop.`n" -ForegroundColor DarkGray

if ($Reload) {
    $parts = $binding.Split(":")
    & $venvPython -m uvicorn app.main:app --host $parts[0] --port $parts[1] --reload
} else {
    & $venvPython -m app.main
}
