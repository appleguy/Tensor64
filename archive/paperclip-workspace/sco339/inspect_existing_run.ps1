$ErrorActionPreference='Stop'
$p=Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -eq 117232 -or $_.ParentProcessId -eq 117232 -or $_.CommandLine -match 'sco339|student_bpb'} | Select-Object ProcessId,ParentProcessId,Name,CommandLine
$dirs=@('E:\Tensor64\sco339','E:\Tensor64\sco339_eval','E:\Tensor64\sco339_evaluation')
$files=@(foreach($d in $dirs){if(Test-Path $d){Get-ChildItem -LiteralPath $d -Recurse -File | Select-Object -First 40 FullName,Length,LastWriteTimeUtc}})
[ordered]@{utc=[DateTime]::UtcNow.ToString('o');processes=@($p);files=$files;lease=@(Get-Content '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv')} | ConvertTo-Json -Depth 5 -Compress
