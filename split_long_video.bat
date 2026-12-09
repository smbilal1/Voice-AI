@echo off
title Split a long video into parts
chcp 65001 >nul
rem Drag a long video onto this file. It is cut into parts under 5 minutes (at pauses in
rem speech), saved in a "<name> parts" folder next to the video.
if "%~1"=="" (
  echo Drag a video file onto this .bat file to split it.
  pause
  exit /b
)
cd /d D:\Voice-AI-GPU
.\venv\Scripts\python.exe -X utf8 dubbing\chunks.py split "%~1"
echo.
pause
