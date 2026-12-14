@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run setup_windows.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
set PYTHONPATH=src
set CHURN_STORE_DIR=%CD%\data\store
if not exist artifacts\registry.json (
  echo No trained model found. Run setup_windows.bat first.
  pause
  exit /b 1
)
echo Running a local scoring and drift-monitoring cycle...
python -m churn.scheduler --once
if errorlevel 1 (
  echo The scoring cycle failed. See the error above.
  pause
  exit /b 1
)
echo.
echo Starting Churn Studio at http://127.0.0.1:8000
echo Keep this window open while using the dashboard.
echo Press Ctrl+C to stop the application.
python -m uvicorn churn.api:app --host 127.0.0.1 --port 8000
pause
