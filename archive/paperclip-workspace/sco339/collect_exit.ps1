$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_eval_20261101\GPU1_STAGEA_V1_20261101_01'
$r=Get-Content (Join-Path $root 'RUN_EXIT.json') -Raw | ConvertFrom-Json
$f=@(foreach($name in @('CE_BPB.json','KD_BPB.json','8K_BPB.json','CE_20PROMPT_TEXT.json','KD_20PROMPT_TEXT.json','RUN_EXIT.json')) {$p=Join-Path $root $name;if(Test-Path $p){$h=Get-FileHash $p -Algorithm SHA256;[ordered]@{name=$name;sha256=$h.Hash.ToLowerInvariant()}}})
[ordered]@{utc=[DateTime]::UtcNow.ToString('o');error=$r.error;traceback=$r.traceback;finished=$r.finishedUtc;jobs=$r.jobs;leaseReleaseSha256=$r.leaseReleaseSha256;leaseReleaseError=$r.leaseReleaseError;lease=@(Get-Content '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv');files=$f;gpu=@(& nvidia-smi -i 1 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)} | ConvertTo-Json -Depth 8 -Compress
