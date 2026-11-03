$ErrorActionPreference = 'Stop'
& py -0p
@(Get-ChildItem -LiteralPath 'F:\Tensor64' -Directory | Where-Object {$_.Name -match 'env|python|torch'} | Select-Object FullName) | ConvertTo-Json
@(Get-ChildItem -LiteralPath 'E:\Tensor64' -Directory | Where-Object {$_.Name -match 'env|python|torch'} | Select-Object FullName) | ConvertTo-Json
$meta = Get-Content -LiteralPath 'F:\Tensor64\teacher_candidates\t64-sco396-mellum-student258-20261103-run01\STUDENT_FIRSTBYTE_MAP_AGGREGATE.json' -Raw | ConvertFrom-Json
$meta | Select-Object -Property *path*,*sha* | ConvertTo-Json
$env:CUDA_VISIBLE_DEVICES = ''
& py -3.12 -B -c "import torch; print('torch',torch.__version__,torch.__file__)"
