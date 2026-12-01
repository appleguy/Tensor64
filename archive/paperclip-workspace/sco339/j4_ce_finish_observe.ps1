$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1996_V1'
$files=@('stdout.log','stderr.log','UNCLEAN_EXIT.json')
$f=@(foreach($n in $files){$p=Join-Path $root $n;if(Test-Path -LiteralPath $p){$i=Get-Item -LiteralPath $p;[ordered]@{name=$n;size=$i.Length;last=$i.LastWriteTimeUtc;tail=if($n -like '*.log'){@(Get-Content -LiteralPath $p -Tail 5)}else{$null}}}})
$pids=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in @(144332,148512)} | Select-Object ProcessId,Name,CommandLine)
[ordered]@{utc=[datetime]::UtcNow.ToString('o');files=$f;processes=$pids} | ConvertTo-Json -Depth 6 -Compress
