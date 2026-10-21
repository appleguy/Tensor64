# G-B: rebuild G1 (first 25 files of the G2 dedup order = G1 files, deduped with the FIXED MinHash) as its own root, then locked-eval
$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'; $q='F:\Tensor64\g2\repo\experiments\t64_quality'; $tok='E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1'
$files = ((Get-Content F:\Tensor64\g2\tools\file_order.txt) -split '\s+' | ?{ $_ } | select -First 25) -join ' '
$cmd = "$py $q\g2_build_root_v1.py F:\Tensor64\g2\out\dedup_g2 F:\Tensor64\g2\out\g1fix_root $tok F:\Tensor64\g2\tools\registry_g2_v1.json $files > F:\Tensor64\g2\logs\g1fix_build.log 2>&1 && $py $q\g2_locked_eval_v1.py F:\Tensor64\g2\out\g1fix_root $tok\tokenizer.json > F:\Tensor64\g2\logs\g1fix_locked_eval.log 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $cmd"}
Start-Sleep 8
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g1fix_root*' -and $_.Name -like 'python*' } | %{ (Get-Process -Id $_.ProcessId).PriorityClass='BelowNormal' }
"started $($r.ProcessId) files: $files"
