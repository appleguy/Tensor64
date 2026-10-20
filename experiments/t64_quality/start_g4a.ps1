$py='F:\Tensor64\tools\g2_venv\Scripts\python.exe'
New-Item -ItemType Directory -Force F:\Tensor64\g2\raw_g4a | Out-Null
'cc_p0','cc_p1','cc_p2','cc_p3','cp' | % { $p=$_
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd /c $py F:\Tensor64\g2\tools\g4a_launch.py $p >> F:\Tensor64\g2\logs\g4a_fetch_$p.log 2>&1"}
  "stream $p pid $($r.ProcessId)" }
Start-Sleep 8
Get-CimInstance Win32_Process | ?{ $_.CommandLine -like '*g4a_launch*' -or $_.CommandLine -like '*g1_fetch_v1*' -or $_.Name -eq 'curl.exe' } | %{ try{ (Get-Process -Id $_.ProcessId -EA Stop).PriorityClass='BelowNormal' }catch{} }
