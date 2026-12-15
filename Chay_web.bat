@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3 is required. Install Python, then run this file again.
    pause
    exit /b 1
  )
  echo Creating local Python environment and installing requirements...
  python -m venv .venv
  if errorlevel 1 (
    pause
    exit /b 1
  )
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe server.py --open-browser
pause