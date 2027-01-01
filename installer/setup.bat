@echo off
:: NaviDiffusion - Setup launcher
:: Double-click this on any new Windows PC to get fully set up.
:: It looks at your graphics card and installs what fits it (up to ~8 GB). Options: setup.ps1

echo.
echo  Starting NaviDiffusion setup...
echo  This will install Python, packages, and optional models.
echo.

:: From a PowerShell 7 prompt this variable points Windows PowerShell at modules it can't load ("Get-FileHash is not recognized")
set "PSModulePath="
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*

if errorlevel 1 (
    echo.
    echo  Setup encountered an error. See messages above.
    pause
    exit /b 1
)
