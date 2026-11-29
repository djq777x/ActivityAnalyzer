@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
if defined PYTHON_EXE (
 "%PYTHON_EXE%" -m venv .venv
) else (
 py -3.10 -m venv .venv
)
if errorlevel 1 (
 echo Python 3.10+ is required. Set PYTHON_EXE to its full python.exe path and retry.
 exit /b 1
)
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pytest tests -q
