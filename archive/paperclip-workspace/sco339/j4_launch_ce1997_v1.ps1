$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_eval_20261101'
$sup='N:\Paperclip\workspaces\tensor64\sco339\UNCLEAN_j4_ce1997_supervisor_candidate_v1.py'
$lock=Join-Path $base 'UNCLEAN_J4_CE1997_LAUNCH_ONCE_V1.lock'
$out=Join-Path $base 'UNCLEAN_J4_CE1997_SUPERVISOR_V1.stdout.log'
$err=Join-Path $base 'UNCLEAN_J4_CE1997_SUPERVISOR_V1.stderr.log'
if((Get-FileHash -LiteralPath $sup -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'a70d53308ed75a781b3c52f5805122e4a2564aa8736353b70ec65c1b7fd66834'){throw 'supervisor hash mismatch'}
if(Test-Path -LiteralPath 'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1997_V1'){throw 'supervisor output exists'}
$handle=[System.IO.File]::Open($lock,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::Read)
try {$stamp=[Text.Encoding]::UTF8.GetBytes([datetime]::UtcNow.ToString('o'));$handle.Write($stamp,0,$stamp.Length);$handle.Flush($true)} finally {$handle.Dispose()}
$proc=Start-Process -FilePath 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -ArgumentList @('-u',$sup) -WorkingDirectory $base -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
[ordered]@{pid=$proc.Id;launch_utc=[datetime]::UtcNow.ToString('o');supervisor_sha256='a70d53308ed75a781b3c52f5805122e4a2564aa8736353b70ec65c1b7fd66834';lock=$lock;note='supervisor started; admission and child launch not yet established'} | ConvertTo-Json -Compress
