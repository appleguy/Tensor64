$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1997_V1'
$err='E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_CE1997_SUPERVISOR_V1.stderr.log'
$lease='\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$result=[ordered]@{captured_utc=[datetime]::UtcNow.ToString('o');supervisor_pid=@(Get-CimInstance Win32_Process | Where-Object {$_.CommandLine -match 'UNCLEAN_j4_ce1997_supervisor_candidate_v1.py' -and $_.Name -match 'python'} | Select-Object -ExpandProperty ProcessId);gpu1_lease=@(Get-Content -LiteralPath $lease | Where-Object {$_ -match '^1\t'});files=@{}}
foreach($name in @('UNCLEAN_ADMISSION.json','UNCLEAN_ACTIVE.json','UNCLEAN_EXIT.json')){
 $p=Join-Path $base $name
 if(Test-Path -LiteralPath $p){$result.files[$name]=[ordered]@{sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();body=(Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json)}}
}
if((Test-Path -LiteralPath $err) -and (Get-Item -LiteralPath $err).Length -gt 0){$result.supervisor_stderr=Get-Content -LiteralPath $err -Tail 8}
$result | ConvertTo-Json -Depth 12 -Compress
