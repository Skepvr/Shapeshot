@echo off
setlocal
cd /d "%~dp0"
title Shapeshot setup
echo ==================================================
echo   Shapeshot setup  (one time, about 5 GB download)
echo ==================================================

rem --- find Python 3.10 - 3.13 (3.12 or 3.11 preferred) ---
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then run this again.
  pause
  exit /b 1
)
echo Using: %PY%
%PY% --version

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Creating a private Python environment in .venv ...
  %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"

"%VPY%" -m pip install --upgrade pip || goto :fail

echo.
echo Installing PyTorch with NVIDIA CUDA support (about 3 GB)...
echo (CUDA 12.8 build: works on your GTX 1660 Super AND a future RTX 50-series card)
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail

echo.
echo Installing the other libraries...
"%VPY%" -m pip install -r requirements.txt || goto :fail

"%VPY%" setup_helper.py || goto :fail

echo.
echo ==================================================
echo   Setup finished. Double-click start.bat to run.
echo ==================================================
pause
exit /b 0

:fail
echo.
echo *** Setup stopped because of an error (see the messages above). ***
echo Fix the problem, then run setup.bat again - it skips finished steps.
pause
exit /b 1
