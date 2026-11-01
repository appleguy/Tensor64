@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 11
set "SOURCE_ROOT=F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101"
set "ROOT=%SOURCE_ROOT%\Q8XL-SCORER-V11-20261101-01"
set "SRC=%ROOT%\src"
set "LLAMA_INCLUDE=%SOURCE_ROOT%\toolchain\llama.cpp-b11716\include"
set "GGML_INCLUDE=%SOURCE_ROOT%\toolchain\llama.cpp-b11716\ggml\include"
set "T64_LIBDIR=%SOURCE_ROOT%\scorer-bin\import-libs"
set "PY=C:\Users\Tech\AppData\Local\Programs\Python\Python312"
cl.exe /nologo /std:c++17 /EHsc /O2 /GL /arch:AVX2 "/I%LLAMA_INCLUDE%" "/I%GGML_INCLUDE%" "/I%SRC%" "/I%PY%\include" "%SRC%\c1_posttrained_cofit_sparse_gpu1_v4.cpp" "%SRC%\cache_math.cpp" "%T64_LIBDIR%\llama.lib" "%T64_LIBDIR%\ggml.lib" "%T64_LIBDIR%\ggml-base.lib" "%PY%\libs\python312.lib" /link /LTCG "/OUT:%ROOT%\bin\c1_posttrained_cofit_sparse_gpu1_v11.exe"
if errorlevel 1 exit /b 12
echo SCO301_Q8XL_REPINNED_NATIVE_SCORER_V11_BUILT
