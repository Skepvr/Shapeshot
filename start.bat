@echo off
cd /d "%~dp0"
title Shapeshot
if not exist ".venv\Scripts\python.exe" (
  echo Shapeshot isn't installed yet. Double-click setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app.py
echo.
echo Shapeshot stopped.
pause
