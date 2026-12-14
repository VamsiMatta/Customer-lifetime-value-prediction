@echo off
setlocal
cd /d "%~dp0"
echo ==================================================
echo  Churn Studio - Windows local setup (no cloud)
echo ==================================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/ and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  py -3.11 -m venv .venv 2>nul
  if errorlevel 1 py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Could not create virtual environment. Install Python 3.11 or 3.12 and try again.
    pause
    exit /b 1
  )
)
call .venv\Scripts\activate.bat
echo Installing project dependencies. Internet is required for this one-time step...
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist artifacts\registry.json (
  echo Training the initial production model. This can take several minutes...
  set PYTHONPATH=src
  python scripts\train_production.py --dataset telco --model XGB
  if errorlevel 1 goto failed
)
echo.
echo Setup complete. Double-click run_local.bat to start Churn Studio.
pause
exit /b 0
:failed
echo.
echo Setup failed. Check the error above. Python 3.11/3.12 is recommended.
pause
exit /b 1
