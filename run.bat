@echo off
REM ═══════════════════════════════════════════════════════════
REM   RetinaVision AI — One-Click Launcher
REM   Starts both the FastAPI backend and Streamlit frontend
REM ═══════════════════════════════════════════════════════════

echo.
echo   ====================================
echo     RetinaVision AI - Starting Up
echo   ====================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

REM Start FastAPI Backend
echo [1/2] Starting FastAPI Backend on port 8000...
start "RetinaVision - Backend" cmd /k "cd /d %~dp0backend && python main.py"

REM Wait for backend to initialize
echo      Waiting for backend to initialize...
timeout /t 4 /nobreak >nul

REM Start Streamlit Frontend
echo [2/2] Starting Streamlit Frontend on port 8501...
start "RetinaVision - Frontend" cmd /k "cd /d %~dp0frontend && streamlit run app.py --server.port 8501 --browser.gatherUsageStats false"

echo.
echo   ====================================
echo     Both servers are starting!
echo   ====================================
echo.
echo   Backend API:   http://localhost:8000
echo   Backend Docs:  http://localhost:8000/docs
echo   Frontend UI:   http://localhost:8501
echo.
echo   Press any key to exit this launcher...
echo   (The servers will keep running in their own windows)
pause >nul
