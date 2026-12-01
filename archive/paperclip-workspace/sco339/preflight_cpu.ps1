$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'N:\Paperclip\workspaces\tensor64\sco339\preflight_cpu.py'
if($LASTEXITCODE -ne 0){throw "preflight failed: $LASTEXITCODE"}
