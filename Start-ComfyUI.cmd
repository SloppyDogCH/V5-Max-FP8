@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "HF_HOME=%CD%\.local\hf"
set "TORCH_HOME=%CD%\.local\torch"
set "PY=.local\venv\Scripts\python.exe"
"%PY%" -s -B -m tools.node || exit /b 1
"%PY%" -s -B -u ".local\upstream\ComfyUI\main.py" --cpu --offline --listen 127.0.0.1 --port 18295 --disable-metadata --disable-auto-launch
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
