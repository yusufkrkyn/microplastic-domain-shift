@echo off
cd /d "%~dp0"
set PY=%USERPROFILE%\.venvs\mpds\Scripts\python.exe
if not exist "%PY%" (
  echo Python ortami bulunamadi. README.md kurulum adimlarina bakin.
  pause
  exit /b 1
)
echo Uygulama aciliyor, lutfen bekleyin...
"%PY%" app\main.py
if errorlevel 1 pause
