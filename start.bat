@echo off
REM LAMATRON - opens the game in your browser
cd /d "%~dp0"

set "VENV_DIR=%CD%\ttrpg_env"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [INFO] Creating virtual environment...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERREUR] Echec de creation du virtual environment.
        pause
        exit /b 1
    )
)

call ttrpg_env\Scripts\activate
pip install -q -r requirements.txt
python webui.py

REM Pause so you can see messages when it exits
pause
