@echo off
cd /d "%~dp0"
title Shapeshot (phone access ON)
if not exist ".venv\Scripts\python.exe" goto :nosetup
".venv\Scripts\python.exe" -c "import flask, torch, trimesh" >nul 2>nul
if errorlevel 1 goto :nosetup
set SHAPESHOT_PHONE=1
".venv\Scripts\python.exe" app.py
echo.
echo Shapeshot stopped.
pause
exit /b 0

:nosetup
echo Shapeshot isn't fully installed yet.
echo Double-click setup.bat first (it downloads everything, about 5 GB),
echo then run this file again.
pause
exit /b 1
