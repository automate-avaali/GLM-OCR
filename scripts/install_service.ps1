<#
.SYNOPSIS
    Register the API as a Windows service using NSSM, so it survives reboots.

.DESCRIPTION
    A plain `python -m app.main` in a console window dies with the RDP session.
    NSSM (https://nssm.cc/download) wraps the process as a real service with
    automatic restart and log redirection.

    Run this from an ELEVATED PowerShell prompt.

.EXAMPLE
    .\scripts\install_service.ps1
    .\scripts\install_service.ps1 -Remove
#>
[CmdletBinding()]
param(
    [string]$ServiceName = "GLM-OCR",
    # Full path to nssm.exe. Auto-detected on PATH when omitted.
    [string]$Nssm = "",
    # Also open the configured port on the Windows firewall.
    [switch]$OpenFirewall,
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this from an elevated PowerShell prompt (Run as Administrator)."
}

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
$logDir = Join-Path $ProjectRoot "logs"

if (-not $Nssm) {
    $found = Get-Command nssm.exe -ErrorAction SilentlyContinue
    if ($found) {
        $Nssm = $found.Source
    } else {
        throw "nssm.exe not found. Download it from https://nssm.cc/download and pass -Nssm <path>."
    }
}

if ($Remove) {
    Write-Host "Stopping and removing $ServiceName..." -ForegroundColor Yellow
    & $Nssm stop $ServiceName
    & $Nssm remove $ServiceName confirm
    Write-Host "Removed." -ForegroundColor Green
    return
}

if (-not (Test-Path $venvPython)) { throw "No venv found. Run .\scripts\install.ps1 first." }
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force -Path $logDir | Out-Null }

Write-Host "Registering service '$ServiceName'..." -ForegroundColor Cyan
& $Nssm install $ServiceName $venvPython "-m" "app.main"
& $Nssm set $ServiceName AppDirectory $ProjectRoot
& $Nssm set $ServiceName DisplayName "GLM-OCR API"
& $Nssm set $ServiceName Description "CPU OCR service (GLM-OCR + FastAPI)"
& $Nssm set $ServiceName Start SERVICE_AUTO_START

# Capture stdout/stderr; the app also writes its own rotating log.
& $Nssm set $ServiceName AppStdout (Join-Path $logDir "service-stdout.log")
& $Nssm set $ServiceName AppStderr (Join-Path $logDir "service-stderr.log")
& $Nssm set $ServiceName AppRotateFiles 1
& $Nssm set $ServiceName AppRotateBytes 10485760

# Restart on crash, but back off so a broken config does not spin the CPU.
& $Nssm set $ServiceName AppExit Default Restart
& $Nssm set $ServiceName AppRestartDelay 10000
# Loading the weights takes a while; do not kill a slow but healthy startup.
& $Nssm set $ServiceName AppStopMethodConsole 30000

if ($OpenFirewall) {
    $port = & $venvPython -c "from app.core.config import get_settings; print(get_settings().port)"
    $ruleName = "GLM-OCR API ($port)"

    # -Profile Any, not Domain/Private. A cloud VM is not domain-joined, so
    # Windows classifies its network as Public - a Domain/Private-only rule is
    # created successfully and then never applies, which drops packets silently
    # and looks exactly like a missing cloud firewall rule. On a cloud host the
    # real perimeter is the security group anyway.
    $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if ($existing) {
        # Re-assert the profile: an earlier run may have created it wrongly.
        $existing | Set-NetFirewallRule -Profile Any -Enabled True
        Write-Host "Updated the existing firewall rule to all profiles." -ForegroundColor Green
    } else {
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP `
            -LocalPort $port -Action Allow -Profile Any | Out-Null
        Write-Host "Opened TCP $port on all firewall profiles." -ForegroundColor Green
    }

    # Print the active profile: if this says Public, a Domain/Private rule
    # would have been the silent failure described above.
    Get-NetConnectionProfile | ForEach-Object {
        Write-Host ("  interface '" + $_.InterfaceAlias + "' is category " + $_.NetworkCategory) -ForegroundColor DarkGray
    }
    Get-NetFirewallRule -DisplayName $ruleName |
        Select-Object DisplayName, Enabled, Direction, Action, Profile | Format-List
}

Write-Host "`nStarting $ServiceName..." -ForegroundColor Cyan
& $Nssm start $ServiceName
Start-Sleep -Seconds 3
Get-Service $ServiceName | Format-List Name, Status, StartType

Write-Host "Manage with:" -ForegroundColor Green
Write-Host "  Get-Service $ServiceName"
Write-Host "  Restart-Service $ServiceName"
Write-Host "  Get-Content logs\glm-ocr.log -Tail 50 -Wait"
