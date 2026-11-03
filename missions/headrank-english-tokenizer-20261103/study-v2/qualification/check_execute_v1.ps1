$ErrorActionPreference = 'Stop'
$launch = 'F:\Tensor64\teacher_candidates\sco513-rankpair-20261103-execute-v1'
Get-Content -LiteralPath '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
if (Test-Path -LiteralPath (Join-Path $launch 'stdout.txt')) { Get-Content -LiteralPath (Join-Path $launch 'stdout.txt') -Tail 14 }
if (Test-Path -LiteralPath (Join-Path $launch 'stderr.txt')) { Get-Content -LiteralPath (Join-Path $launch 'stderr.txt') -Tail 12 }
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*rank_pair_v1.py*' } | Select-Object ProcessId,CreationDate
& nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
