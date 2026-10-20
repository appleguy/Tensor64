$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g4a_screen_driver.py 4 >> F:\Tensor64\g2\logs\g4a_screen_1.log 2>&1"}
Start-Sleep 25
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g4a_screen_driver*' -or $_.CommandLine -like '*normalize_common*' -or $_.CommandLine -like '*g1_screen_v1*' } | %{ try{ (Get-Process -Id $_.ProcessId -EA Stop).PriorityClass='BelowNormal' }catch{} }
Get-Content F:\Tensor64\g2\logs\g4a_screen_1.log -Tail 8
