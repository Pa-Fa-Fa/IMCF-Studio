@echo off
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
set "APP=%HERE%app.py"

if not exist "%PY%" (
    echo ERROR: No se encontro el entorno virtual en "%PY%"
    pause
    exit /b 1
)

"%PY%" "%APP%" %*
