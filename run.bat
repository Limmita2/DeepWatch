@echo off
setlocal

set "PYTHON_EXE=%~dp0.venv\Scripts\pythonw.exe"
set "APP_DIR=%~dp0"
set "APP_MAIN=%~dp0main.py"

if not exist "%PYTHON_EXE%" (
    echo Local project Python not found: %PYTHON_EXE%
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%PYTHON_EXE%' -ArgumentList 'main.py' -WorkingDirectory '%APP_DIR%'"
