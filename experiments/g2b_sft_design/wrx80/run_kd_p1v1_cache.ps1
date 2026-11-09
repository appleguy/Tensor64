$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\kd-p1v1-20261109'
$repo = 'E:\z-src\tensor64-g2b-canary'
$py = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:PYTHONPATH = $repo
Set-Location $repo
$status = Join-Path $root 'cache-status.log'
"START cache writer; GPU0" | Tee-Object -FilePath $status -Append
& $py -u "$root\kd_p1v1_cache.py" writer 2>&1 | Tee-Object -FilePath $status -Append
if ($LASTEXITCODE -ne 0) { throw "Cache writer failed ($LASTEXITCODE); no manifest frozen" }
& $py -u "$root\kd_p1v1_cache.py" freeze 2>&1 | Tee-Object -FilePath $status -Append
if ($LASTEXITCODE -ne 0) { throw "Cache freeze failed ($LASTEXITCODE)" }
"COMPLETE $root\cache.json" | Tee-Object -FilePath $status -Append
