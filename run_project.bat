@echo off
setlocal

:: This file uses ASCII messages for reliable double-click execution on Windows.
:: UTF-8 also lets Python display its Chinese status messages correctly.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"

echo.
echo ============================================
echo   CommunityRiskDetection - One-click Run
echo ============================================
echo.

:: Check Python before starting.
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3 and add it to PATH.
    goto :failed
)

:: Install dependencies only when they are missing.
python -c "import pandas, yaml, sklearn, joblib, streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing project dependencies...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check your network and retry.
        goto :failed
    )
)

echo [1/6] Running tests...
python -m unittest discover -s tests -v
if errorlevel 1 (
    echo [ERROR] Tests failed. Stopping.
    goto :failed
)

echo.
echo [2/6] Preparing five trained labeling functions...
python scripts\train_labeling_functions.py --if-missing
if errorlevel 1 (
    echo [ERROR] Labeling function training failed.
    goto :failed
)

echo.
echo [3/6] Generating demo weak labels...
python scripts\generate_weak_labels.py --input data\demo\learned_function_posts.csv --output data\processed\demo_learned_weak_labeled.csv
if errorlevel 1 (
    echo [ERROR] Demo weak-label generation failed.
    goto :failed
)

echo.
echo [4/6] Checking formal raw data...
if exist data\raw\raw_posts.csv (
    python scripts\generate_weak_labels.py
    if errorlevel 1 (
        echo [ERROR] Formal weak-label generation failed. Check data\raw\raw_posts.csv.
        goto :failed
    )
    echo [DONE] Formal output: data\processed\learned_weak_labeled.csv
) else (
    echo [SKIP] data\raw\raw_posts.csv was not found.
    echo        See data\processed\demo_learned_weak_labeled.csv for the demo result.
)

echo.
echo [5/6] Training the classifier on votes and human labels...
python scripts\train.py
if errorlevel 1 (
    echo [ERROR] Vote classifier training failed.
    goto :failed
)

echo.
echo [6/6] Evaluating saved model...
python scripts\evaluate.py
if errorlevel 1 (
    echo [ERROR] Model evaluation failed.
    goto :failed
)

echo.
echo All currently implemented functions have finished.
echo Use scripts\predict.py after a model has been trained.
set "RUN_EXIT=0"
goto :end

:failed
set "RUN_EXIT=1"
echo.
echo Run did not complete. Keep this window open to view the error.

:end
echo.
pause
endlocal & exit /b %RUN_EXIT%
