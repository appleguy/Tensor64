$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_eval_20261101'
$root=Join-Path $base 'GPU2_KD_GENERATION_V2_20261102_01'
$files=@(foreach($name in @('ADMISSION.json','LAUNCH.json','EXIT.json','KD_20PROMPT_TEXT.json')){$p=Join-Path $root $name;if(Test-Path $p){[ordered]@{name=$name;size=(Get-Item $p).Length;sha256=(Get-FileHash $p -Algorithm SHA256).Hash.ToLowerInvariant()}}})
$stderr=Join-Path $base 'kd_gpu2_supervisor_v2.stderr'
$stdout=Join-Path $base 'kd_gpu2_supervisor_v2.stdout'
[ordered]@{utc=[DateTime]::UtcNow.ToString('o');files=$files;stdout=if(Test-Path $stdout){@(Get-Content $stdout -Tail 4)}else{@()};stderrLength=if(Test-Path $stderr){(Get-Item $stderr).Length}else{0};process=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -eq 146096 -or $_.ParentProcessId -eq 146096} | Select-Object ProcessId,ParentProcessId,Name);lease=@(Get-Content '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv' | Where-Object {$_ -match '^2\t'});gpu=@(& nvidia-smi -i 2 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)} | ConvertTo-Json -Depth 5 -Compress
