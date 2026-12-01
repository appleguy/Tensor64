$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1996_V3'
$out=[ordered]@{utc=[datetime]::UtcNow.ToString('o');processes=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in @(147448,142792) -or $_.ParentProcessId -in @(147448,142792)} | Select-Object ProcessId,ParentProcessId,Name,CommandLine)}
$exit=Join-Path $root 'UNCLEAN_EXIT.json'
if(Test-Path -LiteralPath $exit){$out.exit_sha256=(Get-FileHash -LiteralPath $exit -Algorithm SHA256).Hash.ToLowerInvariant();$out.exit=Get-Content -LiteralPath $exit -Raw | ConvertFrom-Json}
$final='E:\Tensor64\sco339_j4_20261102\1996_KD\final.pt'
if(Test-Path -LiteralPath $final){$f=Get-Item -LiteralPath $final;$out.final=[ordered]@{length=$f.Length;last_write_utc=$f.LastWriteTimeUtc.ToString('o')}}
$out | ConvertTo-Json -Depth 12 -Compress
