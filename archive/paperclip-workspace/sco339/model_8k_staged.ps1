$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_model_8k_cpu_smoke_20261101.py'
if((Get-FileHash $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'ef0c16083a99893799a720a48f7b2e1dc450631cf66f4be334562bc88c3d8d19'){throw 'hash mismatch'}
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -u $p
if($LASTEXITCODE -ne 0){throw "smoke failed $LASTEXITCODE"}
