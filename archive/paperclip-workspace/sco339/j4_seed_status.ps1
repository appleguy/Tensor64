$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_SEED_CPU_V1.json'
$proc=@(Get-CimInstance Win32_Process | Where-Object {$_.CommandLine -match 'j4_seed_cpu.py' -and $_.ProcessId -ne $PID} | Select-Object ProcessId,ParentProcessId,Name)
[ordered]@{exists=(Test-Path $p);sha256=if(Test-Path $p){(Get-FileHash $p -Algorithm SHA256).Hash.ToLowerInvariant()}else{$null};process=$proc} | ConvertTo-Json -Compress
if(Test-Path $p){Get-Content -LiteralPath $p -Raw -Encoding utf8}
