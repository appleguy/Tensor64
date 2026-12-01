$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'N:\Paperclip\workspaces\tensor64\sco339\j4_kd1996_release_recovery_v1.py'
exit $LASTEXITCODE
