@echo off
title TalkWise System Launcher (FastAPI Backend + Streamlit UI)
cd /d "C:\Drivers\personalized-ted-talks-recommender"

echo ==============================================================
echo   TALKWISE: FULL-STACK UNIFIED SYSTEM LAUNCHER
echo ==============================================================
echo  1. FastAPI Backend REST API:  http://127.0.0.1:8000
echo  2. Interactive Swagger Docs:  http://127.0.0.1:8000/docs
echo  3. Streamlit Web Application: http://127.0.0.1:8501
echo ==============================================================

"C:\Python314\python.exe" src\run_system.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Retrying with default python in PATH...
    python src\run_system.py
)
pause
