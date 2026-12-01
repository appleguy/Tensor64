$ErrorActionPreference = 'Stop'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u 'E:\Tensor64\sco339_eval_20261101\j4_kd_gradient_cpu_v2.py'
exit $LASTEXITCODE
