$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1997_V1'
$result=[ordered]@{utc=[datetime]::UtcNow.ToString('o');files=@{};lease=@(Get-Content -LiteralPath '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv' | Where-Object {$_ -match '^1\t'})}
foreach($name in @('UNCLEAN_ADMISSION.json','UNCLEAN_ACTIVE.json','UNCLEAN_EXIT.json')){$p=Join-Path $base $name;if(Test-Path -LiteralPath $p){$result.files[$name]=[ordered]@{sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();body=(Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json)}}}
$p='E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_KD1997_SUPERVISOR_V1.stderr.log'
if((Test-Path -LiteralPath $p) -and (Get-Item -LiteralPath $p).Length -gt 0){$result.supervisor_stderr=@(Get-Content -LiteralPath $p -Tail 10)}
$progress='E:\Tensor64\sco339_j4_20261102\1997_KD\progress.jsonl'
if(Test-Path -LiteralPath $progress){$result.last_progress=@(Get-Content -LiteralPath $progress -Tail 1)}
$result | ConvertTo-Json -Depth 12 -Compress
