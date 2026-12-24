@echo off
echo ========================================================
echo Starting PlantGuard AI Server...
echo ========================================================
cd /d "%~dp0\.."
py backend/run.py
pause
