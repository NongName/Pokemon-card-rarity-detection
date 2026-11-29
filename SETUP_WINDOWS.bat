@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python setup_environment.py
) else (
    py -3.12 setup_environment.py
)
if errorlevel 1 (
    echo.
    echo Setup failed. Install Python 3.12 and read the error above.
    echo If the py launcher cannot find Python 3.12, try: python setup_environment.py
    pause
    exit /b 1
)
echo.
echo Setup finished. Double-click START_WINDOWS.bat next.
pause
