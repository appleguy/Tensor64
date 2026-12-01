$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'N:\Paperclip\workspaces\tensor64\sco339\model_8k_cpu_smoke.py'
if($LASTEXITCODE -ne 0){throw "smoke failed: $LASTEXITCODE"}
