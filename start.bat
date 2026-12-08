@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
".venv\Scripts\python.exe" -m apps.local_app
