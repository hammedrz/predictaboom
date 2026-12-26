@echo off
rem Double-click to play on Windows.
cd /d "%~dp0"
if not exist .venv uv sync --python 3.12 --no-dev
.venv\Scripts\python -m outrun.play %*
if errorlevel 1 pause
