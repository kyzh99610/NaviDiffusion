@echo off
rem Updates a copy made from the ZIP. Models, settings, pictures and the Python environments are not touched.
set "PSModulePath="
rem One line on purpose: cmd reads a batch file while it runs, and this file may be replaced by the update.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1" %* & pause & exit /b
