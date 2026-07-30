<#
.SYNOPSIS
    Create the virtual environment and install dependencies.

.DESCRIPTION
    Idempotent: re-run it after a `git pull` to pick up dependency changes.
    Written for Windows PowerShell 5.1, which is what ships with Windows Server.

.EXAMPLE
    .\scripts\install.ps1
    .\scripts\install.ps1 -Dev
    .\scripts\install.ps1 -Python "C:\Program Files\Python311\python.exe"
#>
[CmdletBinding()]
param(
    # Interpreter to build the venv from. Auto-detected when omitted.
    [string]$Python = "",
    # Also install pytest/ruff.
    [switch]$Dev,
    # Recreate the venv from scratch.
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"

# Resolve the project root from this script's location, so the script works no
# matter which directory it is invoked from.
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
Write-Host "Project root: $ProjectRoot" -ForegroundColor Cyan

# --- Locate an interpreter --------------------------------------------------
function Find-Python {
    param([string]$Explicit)

    if ($Explicit) {
        if (-not (Test-Path $Explicit)) { throw "No interpreter at $Explicit" }
        return $Explicit
    }

    # Prefer 3.11/3.12: they have the widest wheel coverage for the ML stack.
    foreach ($version in @("3.11", "3.12", "3.13")) {
        $found = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { return $found.Trim() }
    }

    $onPath = Get-Command python -ErrorAction SilentlyContinue
    if ($onPath) {
        Write-Host "Falling back to python on PATH; 3.11 or 3.12 is recommended." -ForegroundColor Yellow
        return $onPath.Source
    }

    throw "No Python found. Install Python 3.11 from https://www.python.org/downloads/"
}

$interpreter = Find-Python -Explicit $Python
$reportedVersion = & $interpreter --version
Write-Host "Interpreter : $interpreter ($reportedVersion)" -ForegroundColor Cyan

# --- Virtual environment ----------------------------------------------------
$venv = Join-Path $ProjectRoot "venv"
$venvPython = Join-Path $venv "Scripts\python.exe"

if ($Recreate -and (Test-Path $venv)) {
    Write-Host "Removing the existing venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $venv
}

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating venv..." -ForegroundColor Cyan
    & $interpreter -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
} else {
    Write-Host "Reusing the existing venv." -ForegroundColor DarkGray
}

# --- Dependencies -----------------------------------------------------------
Write-Host "`nUpgrading pip, setuptools, wheel..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

if ($Dev) { $reqFile = "requirements\dev.txt" } else { $reqFile = "requirements\windows-cpu.txt" }
Write-Host "`nInstalling $reqFile (torch is ~200 MB, give it a few minutes)..." -ForegroundColor Cyan
& $venvPython -m pip install -r (Join-Path $ProjectRoot $reqFile)
if ($LASTEXITCODE -ne 0) { throw "dependency install failed" }

# --- Local configuration ----------------------------------------------------
$envFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $ProjectRoot ".env.example") $envFile
    Write-Host "`nCreated .env from .env.example — edit GLMOCR_MODEL_PATH before starting." -ForegroundColor Yellow
} else {
    Write-Host "`n.env already exists; leaving it untouched." -ForegroundColor DarkGray
}

foreach ($dir in @("data\uploads", "data\outputs", "data\temp", "logs")) {
    $path = Join-Path $ProjectRoot $dir
    if (-not (Test-Path $path)) { New-Item -ItemType Directory -Force -Path $path | Out-Null }
}

# --- Report -----------------------------------------------------------------
Write-Host "`nInstalled versions:" -ForegroundColor Cyan
& $venvPython -c @"
import platform, torch, transformers, fastapi
print(f'  python       {platform.python_version()} {platform.architecture()[0]}')
print(f'  torch        {torch.__version__}')
print(f'  transformers {transformers.__version__}')
print(f'  fastapi      {fastapi.__version__}')
print(f'  threads      {torch.get_num_threads()}')
"@

Write-Host "`nInstall complete." -ForegroundColor Green
Write-Host "Next:" -ForegroundColor Green
Write-Host "  1. Edit .env  (GLMOCR_MODEL_PATH, GLMOCR_API_KEYS)"
Write-Host "  2. .\venv\Scripts\python.exe scripts\download_model.py"
Write-Host "  3. .\venv\Scripts\python.exe scripts\smoke_test.py"
Write-Host "  4. .\scripts\run_api.ps1"
