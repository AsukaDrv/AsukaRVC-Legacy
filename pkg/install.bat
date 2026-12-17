@echo off
REM AsukaRVC Legacy installer for Windows.
REM Dependencies live in pkg\requirements.txt, so you never have to pass -r yourself.
REM Usage (from the project root):  install.bat   or   pkg\install.bat

cd /d "%~dp0.."
set PYTHON_VERSION=3.13
set REQUIREMENTS=pkg\requirements.txt

where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Install it first:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo Then run this script again.
    exit /b 1
)

REM uv downloads Python 3.13 automatically if it is not on this machine.
uv venv --python %PYTHON_VERSION% .venv || exit /b 1
uv pip install --python .venv\Scripts\python.exe -r %REQUIREMENTS% || exit /b 1

echo.
echo Done. Activate the environment with:  .venv\Scripts\activate
echo Then start the web UI with:           python demo.py
