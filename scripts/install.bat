@echo off
REM Double-clickable wrapper for install.ps1.
REM -ExecutionPolicy Bypass avoids editing the machine-wide policy on a server
REM where unsigned scripts are blocked by default.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
endlocal
