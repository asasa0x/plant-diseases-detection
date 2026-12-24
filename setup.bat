@echo off
title PlantGuard AI - Setup & Launch
color 0A
echo.
echo ============================================================
echo    PlantGuard AI - Plant Disease Detection System
echo    Automated Setup ^& Launch Script
echo ============================================================
echo.

REM --- Step 1: Check if Python is installed ---
echo [1/3] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% == 0 (
    for /f "tokens=*" %%i in ('python --version 2^>^&1') do echo        Found: %%i
    goto :install_deps
)

py --version >nul 2>&1
if %errorlevel% == 0 (
    for /f "tokens=*" %%i in ('py --version 2^>^&1') do echo        Found: %%i
    goto :install_deps_py
)

echo.
echo [ERROR] Python is NOT installed on this computer.
echo         Please install Python from: https://www.python.org/downloads/
echo         IMPORTANT: Check "Add Python to PATH" during installation.
echo.
pause
exit /b 1

REM --- Step 2: Install dependencies ---
:install_deps
echo.
echo [2/3] Installing required Python libraries...
echo        This may take a few minutes on first run...
echo.
python -m pip install --upgrade pip >nul 2>&1
python -m pip install -r "%~dp0requirements.txt"
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to install dependencies. Check your internet connection.
    pause
    exit /b 1
)
echo.
echo        All dependencies installed successfully!
goto :start_server

:install_deps_py
echo.
echo [2/3] Installing required Python libraries...
echo        This may take a few minutes on first run...
echo.
py -m pip install --upgrade pip >nul 2>&1
py -m pip install -r "%~dp0requirements.txt"
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to install dependencies. Check your internet connection.
    pause
    exit /b 1
)
echo.
echo        All dependencies installed successfully!
goto :start_server_py

REM --- Step 3: Start the application ---
:start_server
echo.
echo [3/3] Starting PlantGuard AI Server...
echo ============================================================
echo    The application will open in your web browser shortly.
echo    URL: http://127.0.0.1:5000
echo    Press Ctrl+C to stop the server.
echo ============================================================
echo.
cd /d "%~dp0"
python backend/run.py
pause
exit /b 0

:start_server_py
echo.
echo [3/3] Starting PlantGuard AI Server...
echo ============================================================
echo    The application will open in your web browser shortly.
echo    URL: http://127.0.0.1:5000
echo    Press Ctrl+C to stop the server.
echo ============================================================
echo.
cd /d "%~dp0"
py backend/run.py
pause
exit /b 0
