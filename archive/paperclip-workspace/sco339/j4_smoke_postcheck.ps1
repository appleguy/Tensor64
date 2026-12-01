$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'E:\Tensor64\sco339_eval_20261101\j4_smoke_postcheck_v1.py'
exit $LASTEXITCODE
