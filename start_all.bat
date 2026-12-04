@echo off
title TalkWise - Unified Single-URL Launcher
cd /d "%~dp0"

echo ==============================================================
echo   TALKWISE: PERSONALIZED TED TALKS RECOMMENDATION SYSTEM
echo ==============================================================
echo   Unified Web Application: http://localhost:8501
echo ==============================================================

"C:\Python314\python.exe" src\run_system.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Retrying with default python in PATH...
    python src\run_system.py
)
pause
