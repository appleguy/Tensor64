$base='E:\Tensor64\sco139'
$r=@{utc=[DateTime]::UtcNow.ToString('o');gpus=@(& nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader -i 0,1);lease=[IO.File]::ReadAllText('N:\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv');outputs=@(Get-ChildItem -LiteralPath "$base\cache8_v2" | Select-Object Name,Length);stdout=@(Get-Content -LiteralPath "$base\cache8_v2.stdout" -Tail 8);stderr=@(Get-Content -LiteralPath "$base\cache8_v2.stderr" -Tail 3);sampler=@(Get-Content -LiteralPath "$base\cache8_v2.vram.jsonl" -Tail 3)}
foreach($k in @('QUALIFICATION.json','MANIFEST.json')){if(Test-Path -LiteralPath "$base\cache8_v2\$k"){$r[$k]=Get-Content -Raw -LiteralPath "$base\cache8_v2\$k"}}
if(Test-Path -LiteralPath "$base\SUPERVISOR_EXIT_v2.json"){$r.exit=Get-Content -Raw -LiteralPath "$base\SUPERVISOR_EXIT_v2.json"}
$r | ConvertTo-Json -Depth 7 -Compress
