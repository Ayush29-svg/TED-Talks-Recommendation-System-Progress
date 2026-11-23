@echo off
title TalkWise - Personalized TED Talks Recommender
cd /d "C:\Drivers\personalized-ted-talks-recommender"

echo ==============================================================
echo   TALKWISE: PERSONALIZED TED TALKS RECOMMENDATION SYSTEM
echo ==============================================================
echo  Starting Streamlit Application...
echo  Local URL: http://localhost:8501
echo ==============================================================

"C:\Python314\python.exe" -m streamlit run src/app.py --server.port 8501 --browser.gatherUsageStats false
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo An error occurred. Retrying with default python in PATH...
    python -m streamlit run src/app.py --server.port 8501 --browser.gatherUsageStats false
)
pause
