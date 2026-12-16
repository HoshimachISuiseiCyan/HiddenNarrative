@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not defined STREAMLIT_SERVER_HEADLESS set "STREAMLIT_SERVER_HEADLESS=false"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    python -m venv .venv
    if errorlevel 1 goto :fail
)
"%PY%" -c "from importlib.util import find_spec;from streamlit.components.v2 import component; assert all(find_spec(x) for x in ['torch','transformers','streamlit','pypinyin','regex','pandas','sklearn','scipy','joblib','requests'])"
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
)
"%PY%" download_model.py
if errorlevel 1 goto :fail
if not exist "data\train.csv" (
    "%PY%" prepare_data.py
    if errorlevel 1 goto :fail
)
if not exist "models\variant_attack.joblib" (
    "%PY%" detector.py train
    if errorlevel 1 goto :fail
)
if not exist "results\latest.json" (
    "%PY%" detector.py test
    if errorlevel 1 goto :fail
)
"%PY%" launch.py
if errorlevel 1 goto :fail
exit /b 0
:fail
echo Function 2 could not start. See the message above.
pause
exit /b 1
