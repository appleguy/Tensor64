$ErrorActionPreference = 'Stop'
$p = 'E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt'
$i = Get-Item -LiteralPath $p
$h = Get-FileHash -LiteralPath $p -Algorithm SHA256
[PSCustomObject]@{path=$i.FullName; bytes=$i.Length; modified_utc=$i.LastWriteTimeUtc.ToString('o'); sha256=$h.Hash.ToLowerInvariant()} | ConvertTo-Json -Compress
