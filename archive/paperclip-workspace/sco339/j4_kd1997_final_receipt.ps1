$ErrorActionPreference='Stop'
$e='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1997_V1\UNCLEAN_EXIT.json'
$c='E:\Tensor64\sco339_j4_20261102\1997_KD\final.pt'
$x=Get-Content -LiteralPath $e -Raw | ConvertFrom-Json
[ordered]@{utc=[DateTime]::UtcNow.ToString('o');exit_sha256=(Get-FileHash -LiteralPath $e -Algorithm SHA256).Hash.ToLowerInvariant();exit_code=$x.exit_code;final_exists=$x.final_exists;release_sha256=$x.lease_release_sha256;release_error=$x.release_error;checkpoint_sha256=(Get-FileHash -LiteralPath $c -Algorithm SHA256).Hash.ToLowerInvariant();checkpoint_bytes=(Get-Item -LiteralPath $c).Length;lease=@(Get-Content -LiteralPath '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv' | Where-Object {$_ -match '^1\t'})} | ConvertTo-Json -Compress
