$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'
0..1 | % { $i=$_
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g3b_screen_driver.py 4 >> F:\Tensor64\g2\logs\g3b_screen_$i.log 2>&1"}
  "driver $i pid $($r.ProcessId)" }
Start-Sleep 8
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g3b_screen_driver*' } | %{ try{ (Get-Process -Id $_.ProcessId -EA Stop).PriorityClass='BelowNormal' }catch{} }
