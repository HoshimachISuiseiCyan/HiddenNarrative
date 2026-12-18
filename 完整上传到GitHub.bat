@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
python -X utf8 -B -u "%~dp0scripts\github_publish.py" --snapshot %*
set "result=%ERRORLEVEL%"
echo.
if not "%result%"=="0" echo [ERROR] Upload did not finish. Check the message above.
if /i not "%~1"=="--check" pause
exit /b %result%
