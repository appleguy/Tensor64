param([string]$Root='E:\Tensor64\kd-scorer-batch')
$ErrorActionPreference='Stop'
$vs='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$nvcc='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe'
$src=Join-Path $Root 'kd_engine_v1\batched_teacher_native.cpp'
$inc='E:\z-bench\sabi-cuda-optimization\llama.cpp-b12086\include'
$ggml='E:\z-bench\sabi-cuda-optimization\llama.cpp-b12086\ggml\include'
$lib='E:\z-build\lightning-stagea-score\attempt02\import-libs'
$obj=Join-Path $Root 'native.obj'; $out=Join-Path $Root 'batched_teacher_native.exe'
$cmd='call "'+$vs+'" >nul && "'+$nvcc+'" -std=c++17 -O2 -x cu -c -I"'+$inc+'" -I"'+$ggml+'" "'+$src+'" -o "'+$obj+'" && "'+$nvcc+'" "'+$obj+'" "'+$lib+'\llama.lib" "'+$lib+'\ggml.lib" "'+$lib+'\ggml-base.lib" -o "'+$out+'"'
& cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) { throw "build failed: $LASTEXITCODE" }
