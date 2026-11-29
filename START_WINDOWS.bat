@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-web\Scripts\python.exe" (
    echo Run SETUP_WINDOWS.bat first and wait for Setup complete.
    pause
    exit /b 1
)
set "PYTHONPYCACHEPREFIX=%CD%\.cache\python"
echo Starting Pokemon Detective Rarity Card...
echo Open http://localhost:8501 in your browser. Keep this window open.
".venv-web\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
if errorlevel 1 (
    echo.
    echo The app could not start. Read the error above; close any other app using port 8501.
)
pause
