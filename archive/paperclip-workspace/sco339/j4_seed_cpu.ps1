$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='2'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'N:\Paperclip\workspaces\tensor64\sco339\j4_seed_cpu.py'
if($LASTEXITCODE -ne 0){throw "seed validation exit $LASTEXITCODE"}
