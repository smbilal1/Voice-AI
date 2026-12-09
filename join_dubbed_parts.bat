@echo off
title Join dubbed parts into one video
chcp 65001 >nul
rem Drag the "<name> parts" folder onto this file once its parts are dubbed in the studio.
rem It joins them into one video (dub + original audio, subtitles) in that folder.
if "%~1"=="" (
  echo Drag the "parts" folder onto this .bat file to join its dubbed parts.
  pause
  exit /b
)
cd /d D:\Voice-AI-GPU
.\venv\Scripts\python.exe -X utf8 dubbing\chunks.py join "%~1"
if errorlevel 1 (
  echo.
  set /p ANS=Join only the parts dubbed so far? [y/N]
)
if /i "%ANS%"=="y" .\venv\Scripts\python.exe -X utf8 dubbing\chunks.py join "%~1" --partial
echo.
pause
