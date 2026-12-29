@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SOURCE="
if /i "%~1"=="--download" goto begin
if /i not "%~1"=="--source" goto usage
if "%~2"=="" goto usage
set "SOURCE=%~f2"
:begin
pushd "%~dp0" || exit /b 1
echo V5 Max Alpha - Built with Fish Audio
echo Read LICENSE, NOTICE and licenses\FISH-AUDIO.txt before using the model.
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "UV_LINK_MODE=copy"
set "UV_NO_PROGRESS=1"
set "PY=.local\venv\Scripts\python.exe"
where uv.exe >nul 2>&1 || goto needuv
if not exist "%PY%" (
  uv venv --python 3.13 ".local\venv" || goto failed
)
uv pip install --python "%PY%" --torch-backend cu130 -r requirements.lock || goto failed
call native\Build.cmd || goto failed
if defined SOURCE (
  "%PY%" -s -B -u -m tools.prepare all --source "%SOURCE%" || goto failed
) else (
  "%PY%" -s -B -u -m tools.prepare all --download || goto failed
)
"%PY%" -s -B -m tools.node || goto failed
call Run.cmd doctor || goto failed
echo Ready. Run Run.cmd to try the two-line example.
popd
exit /b 0
:needuv
echo Install uv and ensure uv.exe is on PATH.
:failed
popd
exit /b 1
:usage
echo Review licenses\FISH-AUDIO.txt before choosing either mode.
echo Install.cmd --source "Path to original official checkpoint shards"
echo Install.cmd --download
echo For the second option, allow about 125 GB of free space.
exit /b 2
