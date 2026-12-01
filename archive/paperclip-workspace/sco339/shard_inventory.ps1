$ErrorActionPreference='Stop'
$p='E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json'
if(!(Test-Path $p)){throw "Missing $p"}
$x=Get-Content -LiteralPath $p -Raw -Encoding utf8 | ConvertFrom-Json
[ordered]@{path=$p;sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();bytes=(Get-Item $p).Length;topLevelKeys=@($x.PSObject.Properties.Name);json=$x} | ConvertTo-Json -Depth 3 -Compress
