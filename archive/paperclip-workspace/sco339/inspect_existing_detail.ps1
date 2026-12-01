$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_eval_20261101'
Get-ChildItem -LiteralPath $root -Recurse -File | Select-Object FullName,Length,LastWriteTimeUtc | ConvertTo-Json -Compress
Get-Content -LiteralPath "$root\SCO339_GPU1_STAGEA_SUPERVISOR_V1.py" -Raw
