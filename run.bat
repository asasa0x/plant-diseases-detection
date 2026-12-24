@echo off
title PlantGuard AI Server
echo ========================================================
echo Starting PlantGuard AI Plant Disease Detection Server...
echo ========================================================
cd /d "%~dp0"
py backend/run.py
pause
