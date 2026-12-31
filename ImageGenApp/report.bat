@echo off
setlocal EnableDelayedExpansion
rem Collects what a bug report needs into logs\report.txt. Nothing is sent anywhere. --no-test skips the GPU self-test.
set "APP_DIR=%~dp0"
set "PYTHON=%APP_DIR%..\python-3.12\python.exe"
if not exist "%PYTHON%" set "PYTHON=%APP_DIR%..\python-rocm\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [ERROR] No Python in this folder yet: run installer\setup.bat or ImageGenApp\install_rocm.bat first.
    pause
    exit /b 1
)
"%PYTHON%" "%APP_DIR%backend\about.py" %*
if exist "%APP_DIR%logs\report.txt" if not defined IMAGEGEN_NO_OPEN start "" notepad "%APP_DIR%logs\report.txt"
if not defined IMAGEGEN_NO_OPEN pause
