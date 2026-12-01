$ErrorActionPreference='Stop'
$source='N:\Paperclip\workspaces\tensor64\sco339\UNCLEAN_j4_kd1997_supervisor_candidate_v1.py'
$base='E:\Tensor64\sco339_eval_20261101'
$sup=Join-Path $base 'UNCLEAN_j4_kd1997_supervisor_candidate_v1.py'
$expected='88c1f5b6aebd825533bdb6d02638e1bc30fd902d444fbfcbc564accafabcff51'
if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw 'source hash mismatch'}
if(Test-Path -LiteralPath $sup){throw 'staged supervisor already exists'}
Copy-Item -LiteralPath $source -Destination $sup
if ((Get-FileHash -LiteralPath $sup -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw 'staged hash mismatch'}
if(Test-Path -LiteralPath 'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_KD1997_V1'){throw 'supervisor root exists'}
$lock=Join-Path $base 'UNCLEAN_J4_KD1997_LAUNCH_ONCE_V1.lock'
$handle=[System.IO.File]::Open($lock,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::Read)
try{$stamp=[Text.Encoding]::UTF8.GetBytes([datetime]::UtcNow.ToString('o'));$handle.Write($stamp,0,$stamp.Length);$handle.Flush($true)}finally{$handle.Dispose()}
$out=Join-Path $base 'UNCLEAN_J4_KD1997_SUPERVISOR_V1.stdout.log'
$err=Join-Path $base 'UNCLEAN_J4_KD1997_SUPERVISOR_V1.stderr.log'
$proc=Start-Process -FilePath 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -ArgumentList @('-u',$sup) -WorkingDirectory $base -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
[ordered]@{pid=$proc.Id;launch_utc=[datetime]::UtcNow.ToString('o');supervisor_sha256=$expected;note='Supervisor started; child and fresh admission not yet established.'} | ConvertTo-Json -Compress
