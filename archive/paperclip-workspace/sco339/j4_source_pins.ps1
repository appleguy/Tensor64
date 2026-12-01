$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'E:\Tensor64\sco339_eval_20261101\j4_source_pins_v1.py'
exit $LASTEXITCODE
