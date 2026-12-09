@echo off
title VocalMorph AI Studio Launcher (GPU)
chcp 65001 >nul
echo ============================================================
echo     VocalMorph AI: Multilingual Voice Studio  [GPU version]
echo ============================================================
echo.
echo Uses the graphics card (NVIDIA GTX 1060) for OmniVoice and Demucs.
echo Runs on its own ports, so the normal studio (D:\Voice-AI) can stay open.
echo.
echo Starting FastAPI Backend on http://127.0.0.1:9000 ...
start "VocalMorph GPU Backend" cmd /k "cd /d D:\Voice-AI-GPU && .\venv\Scripts\python.exe -X utf8 -m uvicorn server:app --host 127.0.0.1 --port 9000"

echo Starting Dubbing Backend on http://127.0.0.1:9001 ...
start "VocalMorph GPU Dubbing" cmd /k "cd /d D:\Voice-AI-GPU && .\venv\Scripts\python.exe -X utf8 -m uvicorn dubbing.api:app --host 127.0.0.1 --port 9001"

echo Starting Voice Studio Backend on http://127.0.0.1:9002 ...
start "VocalMorph GPU Voice Studio" cmd /k "cd /d D:\Voice-AI-GPU && .\venv\Scripts\python.exe -X utf8 -m uvicorn voice_studio.api:app --host 127.0.0.1 --port 9002"

echo Starting React Frontend on http://localhost:3100 ...
start "VocalMorph GPU Frontend" cmd /k "cd /d D:\Voice-AI-GPU\frontend && npm run dev"

echo.
echo Waiting for servers to initialize...
timeout /t 6 >nul
echo Opening your browser to http://localhost:3100 ...
start http://localhost:3100

echo.
echo ============================================================
echo GPU studio is running! Close the terminal windows to stop.
echo ============================================================
pause
