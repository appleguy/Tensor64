$ErrorActionPreference='Stop'
$lease='\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$g=@(& nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.limit --format=csv,noheader,nounits); if($LASTEXITCODE -ne 0){throw 'nvidia-smi GPU query failed'}
$p=@(& nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits); if($LASTEXITCODE -ne 0){throw 'nvidia-smi process query failed'}
$filter=@{LogName='System';StartTime=(Get-Date).AddHours(-24);Level=1,2}
try {$events=@(Get-WinEvent -FilterHashtable $filter -ErrorAction Stop | Where-Object { $_.ProviderName -in @('Microsoft-Windows-WHEA-Logger','Display','nvlddmkm') } | Select-Object RecordId,ProviderName,Id,Level,TimeCreated)} catch {if($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*'){$events=@()}else{throw}}
$q=@(foreach($path in @('T:\z-scratch\t64q1\queue\pending','T:\z-scratch\t64q1\queue\running')){if(!(Test-Path $path)){throw "queue missing $path"};[ordered]@{path=$path;entries=@(Get-ChildItem -LiteralPath $path -Name)}})
[ordered]@{label='HOST / UNCLEAN';utc=[DateTime]::UtcNow.ToString('o');host=$env:COMPUTERNAME;gpu=$g;compute=$p;leases=@(Get-Content -LiteralPath $lease);eFreeBytes=(Get-PSDrive E).Free;pause=(Test-Path 'E:\Tensor64\runs\PAUSE_ALL');policySha256=(Get-FileHash 'E:\z-home\z-agent\ops\wrx80\gpu_policy.json' -Algorithm SHA256).Hash.ToLowerInvariant();queues=$q;events=$events} | ConvertTo-Json -Depth 8 -Compress
