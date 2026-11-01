@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SDK=F:\Tensor64-TeacherEval\CUDA1343-20261101\cuda-13.4.3-isolated-v2"
set "OUT=F:\Tensor64-TeacherEval\CUDA1343-20261101\SMOKE1343-20261101-01"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 51
set "CUDA_PATH=%SDK%"
set "PATH=%SDK%\bin;%SDK%\bin\x64;%PATH%"
"%SDK%\bin\nvcc.exe" -std=c++17 -O2 --generate-code=arch=compute_89,code=sm_89 -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" -I "%SDK%\include" -L "%SDK%\lib\x64" -lcublas -o "%OUT%\cuda1343_smoke.exe" "%OUT%\cuda1343_smoke.cu"
if errorlevel 1 exit /b 52
"%OUT%\cuda1343_smoke.exe"
if errorlevel 1 exit /b 53
echo HOST_ONLY_SMOKE_PASS
