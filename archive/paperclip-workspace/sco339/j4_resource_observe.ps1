$ErrorActionPreference='Stop'
$p='E:\z-home\z-agent\ops\wrx80\gpu_policy.json'
$lease='\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$gpu=& nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,power.limit --format=csv,noheader,nounits
if($LASTEXITCODE -ne 0){throw 'nvidia-smi failed'}
$row=@(Get-Content -LiteralPath $lease -Encoding UTF8 | Where-Object { $_ -match '^1\t' })
if($row.Count -ne 1){throw 'lease row missing or duplicate'}
[ordered]@{captured_utc=[datetime]::UtcNow.ToString('o');policy_sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();gpu=@($gpu);gpu1_lease=$row[0];pause=(Test-Path 'E:\Tensor64\runs\PAUSE_ALL');free_ram_kib=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory} | ConvertTo-Json -Compress
