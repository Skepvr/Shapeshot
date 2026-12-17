@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Shapeshot setup
echo ==================================================
echo   Shapeshot setup  (one time, about 5 GB download)
echo ==================================================
echo.

rem ---- 1. Find Python 3.10 - 3.13 (the AI libraries don't support 3.14 yet) ----
call :find_python
if not defined PY (
  echo No compatible Python found ^(Shapeshot needs 3.10 - 3.13; 3.14 is too new^).
  echo Installing Python 3.12 for you with winget...
  echo.
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  call :find_python
)
if not defined PY (
  echo.
  echo Couldn't install Python 3.12 automatically.
  echo Download it from https://www.python.org/downloads/release/python-3128/
  echo ^(Windows installer 64-bit^), install it, then run setup.bat again.
  echo You can keep your Python 3.14 - both can be installed side by side.
  pause
  exit /b 1
)
echo Using Python: %PY%
"%PY%" --version
echo.

rem ---- 2. Private environment (.venv). Rebuild it if it was made with the wrong Python ----
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
  if errorlevel 1 (
    echo The existing .venv uses an unsupported Python version - rebuilding it...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment in .venv ...
  "%PY%" -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip || goto :fail

rem ---- 3. Libraries ----
echo.
echo Installing PyTorch with NVIDIA CUDA support (about 3 GB)...
echo (CUDA 12.8 build: works on your GTX 1660 Super AND a future RTX 50-series card)
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail

echo.
echo Installing the other libraries...
"%VPY%" -m pip install -r requirements.txt || goto :fail

rem ---- 4. TripoSR code + AI model + GPU check ----
"%VPY%" setup_helper.py || goto :fail

echo.
echo ==================================================
echo   Setup finished!
echo   start.bat             = use it on this PC
echo   start-with-phone.bat  = also use it from your phone
echo ==================================================
pause
exit /b 0

:fail
echo.
echo *** Setup stopped because of an error (see the messages above). ***
echo Fix the problem, then run setup.bat again - it skips finished steps.
pause
exit /b 1

rem ---------------------------------------------------------------------------
:find_python
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
  )
)
if not defined PY (
  for %%D in ("%LOCALAPPDATA%\Programs\Python\Python312" "%LOCALAPPDATA%\Programs\Python\Python311" "%LOCALAPPDATA%\Programs\Python\Python313" "%ProgramFiles%\Python312" "%ProgramFiles%\Python311" "%ProgramFiles%\Python313") do (
    if not defined PY if exist "%%~D\python.exe" set "PY=%%~D\python.exe"
  )
)
if not defined PY (
  for /f "delims=" %%P in ('python -c "import sys; print(sys.executable) if (3,10) <= sys.version_info[:2] <= (3,13) else None" 2^>nul') do set "PY=%%P"
)
exit /b 0
