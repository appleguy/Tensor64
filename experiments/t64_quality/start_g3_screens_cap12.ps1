# G3a driver (4 workers) + one G3b driver (4 workers) = 8 threads, BelowNormal; leaves 4 of the 12-thread cap for root build
$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'
$a = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g3a_screen_driver.py 4 >> F:\Tensor64\g2\logs\g3a_screen.log 2>&1"}
$b = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g3b_screen_driver.py 4 >> F:\Tensor64\g2\logs\g3b_screen_0.log 2>&1"}
Start-Sleep 8
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*screen_driver*' -or $_.CommandLine -like '*g1_screen_v1*' } | %{ try{ (Get-Process -Id $_.ProcessId -EA Stop).PriorityClass='BelowNormal' }catch{} }
"a $($a.ProcessId) b $($b.ProcessId)"
