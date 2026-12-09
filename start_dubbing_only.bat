@echo off
title VocalMorph Dubbing Only (GPU)
chcp 65001 >nul
echo ============================================================
echo      VocalMorph AI: Video Dubbing only  [GPU version]
echo ============================================================
echo.
echo Starts just the dubbing server and the page (no voice-conversion
echo server, no Voice Studio), so it uses less memory.
echo.
echo Starting Dubbing Backend on http://127.0.0.1:9001 ...
start "VocalMorph GPU Dubbing" cmd /k "cd /d D:\Voice-AI-GPU && .\venv\Scripts\python.exe -X utf8 -m uvicorn dubbing.api:app --host 127.0.0.1 --port 9001"

echo Starting the page on http://localhost:3100 ...
start "VocalMorph GPU Frontend" cmd /k "cd /d D:\Voice-AI-GPU\frontend && npm run dev"

echo.
echo Waiting for the servers to start...
timeout /t 6 >nul
echo Opening http://localhost:3100 (choose "Video Dubbing" at the top if it is not already open)
start http://localhost:3100

echo.
echo ============================================================
echo Running. Close the two server windows to stop.
echo ============================================================
pause
