$ErrorActionPreference='Stop'
$r='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'
$b='E:\Tensor64\sco339_eval_20261101'
$x=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');files=@{};lease=@(Get-Content -LiteralPath '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv' | Where-Object {$_ -match '^1\t'});supervisor=@(Get-CimInstance Win32_Process -Filter 'ProcessId=153724' | Select-Object ProcessId,Name)}
foreach($name in @('ADMISSION.json','LAUNCH.json','STATUS.json','EXIT.json')){$p=Join-Path $r $name;if(Test-Path -LiteralPath $p){$x.files[$name]=[ordered]@{sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();body=(Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json)}}}
$err=Join-Path $b 'UNCLEAN_J4_EVAL_SUPERVISOR_V1.stderr.log';if((Test-Path -LiteralPath $err) -and (Get-Item -LiteralPath $err).Length -gt 0){$x.stderr=@(Get-Content -LiteralPath $err -Tail 12)}
$x|ConvertTo-Json -Depth 12 -Compress
