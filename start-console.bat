@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe scripts\serve_console.py
pause
