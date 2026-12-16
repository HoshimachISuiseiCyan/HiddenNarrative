@echo off
setlocal

:: This file is kept in ASCII for reliable double-click execution on Windows.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3 and add it to PATH.
    goto :end
)

python -c "import pandas, yaml, sklearn, joblib, streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing project dependencies...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        goto :end
    )
)

echo Starting the visual system in your browser...
python -m streamlit run app.py

:end
pause
endlocal
