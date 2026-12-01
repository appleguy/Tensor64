$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_eval_20261101'
foreach($f in @('CPU_PREFLIGHT.json','GPU1_STAGEA_V1_20261101_01\RUN_LAUNCH.json','GPU1_STAGEA_V1_20261101_01\RUN_STATUS.json')) { Get-Content -LiteralPath (Join-Path $base $f) -Raw }
