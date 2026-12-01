Select-String -Path C:\Users\Tech\.local\share\z-agent-inference-v2\native_windows_entry.py -Pattern 'logfile' | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }
"=== recent llama-swap activity (find log via process) ==="
$proc = Get-CimInstance Win32_Process -Filter "Name='llama-swap.exe'"
foreach ($p in $proc) { "PID=$($p.ProcessId) CMD=$($p.CommandLine)" }
"=== open log files of llama-swap ==="
Get-Process llama-swap -ErrorAction SilentlyContinue | ForEach-Object { $_.Modules | Where-Object { $_.FileName -like '*.log' } | ForEach-Object { $_.FileName } }
