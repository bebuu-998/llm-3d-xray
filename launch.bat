@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe server.py --device gpu %*
) else if exist "..\llm-surgery\.venv\Scripts\python.exe" (
    ..\llm-surgery\.venv\Scripts\python.exe server.py --device gpu %*
) else (
    python server.py --device gpu %*
)
