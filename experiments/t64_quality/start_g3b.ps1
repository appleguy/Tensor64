$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'
New-Item -ItemType Directory -Force F:\Tensor64\g2\raw_g3b | Out-Null
0..3 | % { $p=$_
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g3b_launch.py $p >> F:\Tensor64\g2\logs\g3b_fetch_p$p.log 2>&1"}
  "part $p pid $($r.ProcessId)" }
Start-Sleep 6
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g3b_launch*' -or $_.CommandLine -like '*g1_fetch_v1*' -or $_.Name -eq 'curl.exe' } | %{ try{ (Get-Process -Id $_.ProcessId -EA Stop).PriorityClass='BelowNormal' }catch{} }
