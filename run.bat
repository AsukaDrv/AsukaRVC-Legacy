@echo off
REM Start AsukaRVC Legacy with the preinstalled runtime in pkg\python.
cd /d "%~dp0"
if not exist pkg\python\python.exe (
    echo The preinstalled runtime is missing.
    echo Download the full package from the Releases page, not the source code.
    pause
    exit /b 1
)
set "PATH=%~dp0pkg\python;%~dp0pkg\python\Scripts;%PATH%"
set PYTHONNOUSERSITE=1
pkg\python\python.exe demo.py %*
if errorlevel 1 pause
