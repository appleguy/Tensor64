$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c F:\Tensor64\tools\g2_venv\Scripts\python.exe F:\Tensor64\g2\repo\experiments\t64_quality\pod_slice_run_v1.py > F:\Tensor64\g2\logs\pod_slice.log 2>&1"}
Start-Sleep 5
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*pod_slice_run*' -and $_.Name -like 'python*' } | %{ (Get-Process -Id $_.ProcessId).PriorityClass='BelowNormal' }
"started $($r.ProcessId)"
