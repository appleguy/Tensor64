$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1996_V3'
$p=Join-Path $root 'UNCLEAN_RELEASE_RECOVERY_V1.json'
$lease='\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
[ordered]@{receipt_sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();receipt=(Get-Content -LiteralPath $p -Raw | ConvertFrom-Json);lease=@(Get-Content -LiteralPath $lease | Where-Object {$_ -match '^1\t'})} | ConvertTo-Json -Depth 10 -Compress
