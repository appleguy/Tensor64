$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='2'
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'N:\Paperclip\workspaces\tensor64\sco339\j4_validate_coverage_cpu.py'
if($LASTEXITCODE -ne 0){throw "coverage exit $LASTEXITCODE"}
