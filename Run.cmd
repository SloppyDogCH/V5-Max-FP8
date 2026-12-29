@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PY=%~dp0.local\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run Install.cmd first.
  exit /b 1
)
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
if "%~1"=="" goto demo
if /i "%~x1"==".json" goto drop
"%PY%" -s -B -u "%~dp0launcher.py" %*
exit /b %ERRORLEVEL%
:drop
"%PY%" -s -B -u "%~dp0launcher.py" run "%~f1"
exit /b %ERRORLEVEL%
:demo
"%PY%" -s -B -u "%~dp0launcher.py" run
set "RC=%ERRORLEVEL%"
if not defined V5MAX_NO_PAUSE pause
exit /b %RC%
