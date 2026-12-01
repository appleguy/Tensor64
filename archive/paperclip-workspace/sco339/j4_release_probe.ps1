$ErrorActionPreference='Stop'
$smi='nvidia-smi.exe'
$gpu=@(& $smi -i 1 --query-gpu=uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
$compute=@(& $smi -i 1 --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader,nounits)
$lease='\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$row=@(Get-Content -LiteralPath $lease | Where-Object {$_ -match '^1\t'})
[ordered]@{utc=[datetime]::UtcNow.ToString('o');gpu=$gpu;compute=$compute;lease=$row} | ConvertTo-Json -Depth 5 -Compress
