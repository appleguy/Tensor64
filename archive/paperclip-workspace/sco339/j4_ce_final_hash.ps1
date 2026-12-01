$ErrorActionPreference='Stop'
$path='E:\Tensor64\sco339_j4_20261102\1996_CE\final.pt'
$item=Get-Item -LiteralPath $path
[ordered]@{utc=[datetime]::UtcNow.ToString('o');path=$path;bytes=$item.Length;sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()} | ConvertTo-Json -Compress
