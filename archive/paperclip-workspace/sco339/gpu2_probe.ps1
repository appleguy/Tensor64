$ErrorActionPreference='Stop'
$x="*[System[TimeCreated[timediff(@SystemTime) <= 86400000] and ((Provider[@Name='Microsoft-Windows-WHEA-Logger'] and (Level=1 or Level=2 or EventID=18 or EventID=20 or EventID=46)) or (Provider[@Name='Display'] and EventID=4101) or (Provider[@Name='nvlddmkm'] and (Level=1 or Level=2)))]]"
$err=$null
$events=@(Get-WinEvent -LogName System -FilterXPath $x -ErrorAction SilentlyContinue -ErrorVariable err)
if($err -and (($err | Out-String) -notmatch 'No events were found')) { throw ($err | Out-String) }
$paths=@('N:\Paperclip\workspaces\tensor64\sco339\student_bpb_v1.py','E:\Tensor64\sco165\source_v2\experiments\t64_quality\t64cs_hybrid.py','E:\Tensor64\sco165\source_v2\experiments\t64_quality\qat_bits_v1.py')
$hashes=@(foreach($p in $paths){if(!(Test-Path -LiteralPath $p)){throw "Missing $p"}; Get-FileHash -LiteralPath $p -Algorithm SHA256 | Select-Object Path,Hash})
$os=Get-CimInstance Win32_OperatingSystem
[ordered]@{label='HOST / UNCLEAN';utc=[DateTime]::UtcNow.ToString('o');gpu=@(& nvidia-smi -i 2 --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.limit --format=csv,noheader,nounits);compute=@(& nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader);events=@($events|Select-Object RecordId,Id,ProviderName,TimeCreated);lease=@(Get-Content '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv');freeMemoryKiB=$os.FreePhysicalMemory;diskFree=(Get-PSDrive E).Free;pause=(Test-Path 'E:\Tensor64\runs\PAUSE_ALL');policySha256=(Get-FileHash 'E:\z-home\z-agent\ops\wrx80\gpu_policy.json' -Algorithm SHA256).Hash;hashes=$hashes} | ConvertTo-Json -Depth 6 -Compress
