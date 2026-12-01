$paths = @('E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt','E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\latest.pt')
foreach ($p in $paths) { if (Test-Path -LiteralPath $p) { Get-Item -LiteralPath $p | Select-Object FullName,Length,LastWriteTimeUtc } else { [PSCustomObject]@{FullName=$p; Missing=$true} } }
