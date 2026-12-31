@echo off
setlocal
rem Run from this script folder even when launched with a shortcut.
cd /d "%~dp0"
rem Create a project-specific environment if one does not exist.
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 py -3.12 -m venv .venv
    if errorlevel 1 (
        echo Please install Python 3.12 or 3.13 from python.org, with the Python launcher.
        pause
        exit /b 1
    )
)
rem Install dependencies once, and create the marker only after a successful install.
if not exist ".venv\crop_setup_complete" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installation failed. Check your internet connection and Python version.
        pause
        exit /b 1
    )
    echo OK>".venv\crop_setup_complete"
)
rem Use the project interpreter rather than a system-wide Python installation.
".venv\Scripts\python.exe" -m streamlit run "Streamlit\streamlit_app.py"
if errorlevel 1 pause
