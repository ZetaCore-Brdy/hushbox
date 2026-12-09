@echo off
cd /d "%~dp0"
if not exist ".local\bin\deep-filter.exe" powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
python -m apps.local_app
