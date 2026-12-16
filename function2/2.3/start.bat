@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist "cache" mkdir "cache"
set "TMP=%CD%\cache"
set "TEMP=%CD%\cache"
set "PIP_NO_CACHE_DIR=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not defined STREAMLIT_SERVER_HEADLESS set "STREAMLIT_SERVER_HEADLESS=false"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    python -m venv .venv
    if errorlevel 1 goto :failed
)
"%PY%" -c "import psutil" >nul 2>&1
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
)
"%PY%" launch.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Function 2.3 could not start. See the message above.
pause
exit /b 1
