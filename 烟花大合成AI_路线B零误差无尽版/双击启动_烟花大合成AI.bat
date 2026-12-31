@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%app\_setup.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] Setup exited with an error. Please check the messages above.
    pause
)
