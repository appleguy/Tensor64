$ErrorActionPreference = 'Stop'
$src = 'E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt'
$dir = 'N:\Tensor64-Private\sco340'
$dst = Join-Path $dir 'ce-final-0fffd9c7.pt'
if (Test-Path -LiteralPath $dst) { throw 'Destination already exists; preserve and verify it separately' }
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Copy-Item -LiteralPath $src -Destination $dst
$h = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLowerInvariant()
if ($h -ne '0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983') { throw "Copy hash mismatch: $h" }
[PSCustomObject]@{path=$dst;sha256=$h;status='copy_verified'} | ConvertTo-Json -Compress
