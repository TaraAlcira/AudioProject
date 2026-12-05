@echo off
REM FOLDS demo: double-click to start. First run creates .venv and installs packages.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment ^(first run only^)...
    python -m venv .venv || py -m venv .venv || (echo Python not found: install it from python.org with "Add to PATH" ticked & pause & exit /b 1)
    ".venv\Scripts\python" -m pip install --upgrade pip
    ".venv\Scripts\python" -m pip install -r requirements.txt || (echo Installing packages failed & pause & exit /b 1)
)
echo Starting FOLDS... open http://127.0.0.1:7860 when it says "Running on local URL"
".venv\Scripts\python" 07_app.py %*
pause
