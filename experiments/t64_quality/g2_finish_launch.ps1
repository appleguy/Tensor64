$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'; $q='F:\Tensor64\g2\repo\experiments\t64_quality'
$tok='E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1'; $root='F:\Tensor64\g2\out\g2_root_a'
$cmd = "$py $q\g2_build_finish_v1.py $root $tok F:\Tensor64\g2\tools\registry_g2_v1.json F:\Tensor64\g2\tools\file_order.txt > F:\Tensor64\g2\logs\g2_build_finish.log 2>&1 && $py $q\g2_locked_eval_v1.py $root $tok\tokenizer.json > F:\Tensor64\g2\logs\g2_locked_eval.log 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $cmd"}
Start-Sleep 6
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g2_build_finish*' -and $_.Name -like 'python*' } | %{ (Get-Process -Id $_.ProcessId).PriorityClass='BelowNormal' }
"started $($r.ProcessId)"
