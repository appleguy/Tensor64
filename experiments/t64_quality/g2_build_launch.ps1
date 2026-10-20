# root build for the G1+G2 dedup output (BelowNormal, 1 process), then locked-eval; log logs\g2_build_root.log
$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'; $q='F:\Tensor64\g2\repo\experiments\t64_quality'
$files = (Get-Content F:\Tensor64\g2\tools\file_order.txt) -join ' '
$files = ($files -split '\s+' | ?{ $_ }) -join ' '
$cmd = "$py $q\g2_build_root_v1.py F:\Tensor64\g2\out\dedup_g2 F:\Tensor64\g2\out\g2_root_a E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1 F:\Tensor64\g2\tools\registry_g2_v1.json $files && $py $q\g2_locked_eval_v1.py F:\Tensor64\g2\out\g2_root_a E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $cmd > F:\Tensor64\g2\logs\g2_build_root.log 2>&1"}
Start-Sleep 8
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g2_build_root_v1*' -and $_.Name -like 'python*' } | %{ (Get-Process -Id $_.ProcessId).PriorityClass='BelowNormal' }
"started $($r.ProcessId) cmdlen $($cmd.Length)"
