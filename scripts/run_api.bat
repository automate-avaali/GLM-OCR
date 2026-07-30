@echo off
REM Double-clickable wrapper for run_api.ps1.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_api.ps1" %*
echo.
pause
endlocal
