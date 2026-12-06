@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "ENV_PYW=E:\conda_envs\gakumas-advisor\pythonw.exe"
set "ENV_PY=E:\conda_envs\gakumas-advisor\python.exe"

if exist "%ENV_PYW%" (
    start "" "%ENV_PYW%" "%~dp0scripts\launch_advisor.py"
) else if exist "%ENV_PY%" (
    start "" "%ENV_PY%" "%~dp0scripts\launch_advisor.py"
) else (
    python "%~dp0scripts\launch_advisor.py"
    pause
)
