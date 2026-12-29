@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined CUDA_PATH goto nocuda
if not exist "%CUDA_PATH%\lib\x64\cuda.lib" goto nocuda
set "VSW=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSW%" goto novs
for /f "usebackq delims=" %%v in (`"%VSW%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%v"
if not defined VSROOT goto novs
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "OUT=%~dp0..\.local\bin"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%OUT%" || exit /b 1
set "OPTS=/nologo /utf-8 /O2 /LD /MT /arch:AVX2 /fp:precise /EHsc"
cl.exe %OPTS% /I"%CUDA_PATH%\include" "%~dp0frame5.cpp" "%CUDA_PATH%\lib\x64\cuda.lib" /link /OUT:route5.dll || exit /b 1
cl.exe %OPTS% "%~dp0stream.cpp" /link /OUT:stream4.dll || exit /b 1
popd
exit /b 0
:novs
echo Install Visual Studio x64 C++ tools with the Windows SDK.
exit /b 1
:nocuda
echo Set CUDA_PATH to the CUDA Toolkit directory.
exit /b 1
