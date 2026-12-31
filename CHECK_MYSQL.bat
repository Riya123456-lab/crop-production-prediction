@echo off
setlocal
cd /d "%~dp0"
rem The connector must be installed in the project environment before testing.
if not exist ".venv\Scripts\python.exe" (
    echo No project virtual environment was found.
    echo Run RUN_STREAMLIT.bat once to install dependencies.
    echo Or open VS Code terminal with your existing Python environment activated.
    pause
    exit /b 1
)
rem Run the full integration checker, not just a login test.
".venv\Scripts\python.exe" check_mysql_integration.py
rem Keep the checker status before pause changes the command status.
set "CHECK_EXIT=%ERRORLEVEL%"
echo.
pause
exit /b %CHECK_EXIT%
