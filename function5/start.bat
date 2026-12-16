@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "TOKENIZERS_PARALLELISM=false"
set "HF_HUB_OFFLINE=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    python -m venv .venv
    if errorlevel 1 goto :failed
)
"%PY%" -c "from importlib.util import find_spec;from streamlit.components.v2 import component;assert all(find_spec(x) for x in ['torch','transformers','streamlit','sklearn','pandas','requests','joblib'])" >nul 2>&1
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
)
"%PY%" download_model.py
if errorlevel 1 goto :failed
if not exist "models\current.json" (
    "%PY%" prepare_data.py
    if errorlevel 1 goto :failed
    "%PY%" detector.py train
    if errorlevel 1 goto :failed
    "%PY%" detector.py test
    if errorlevel 1 goto :failed
)
"%PY%" launch.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Function 5 could not start. See the message above.
pause
exit /b 1
