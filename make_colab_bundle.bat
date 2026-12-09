@echo off
title Pack the studio for Google Colab
chcp 65001 >nul
rem Builds the page and packs the code into colab\upload_to_drive\ (zip + notebook).
rem Upload both files to "My Drive/VocalMorph" in Google Drive. Re-run after code changes.
cd /d D:\Voice-AI-GPU\frontend
call npm run build
if errorlevel 1 (
  echo Building the page failed.
  pause
  exit /b 1
)
cd /d D:\Voice-AI-GPU
.\venv\Scripts\python.exe -X utf8 colab\make_bundle.py
echo.
explorer "D:\Voice-AI-GPU\colab\upload_to_drive"
pause
