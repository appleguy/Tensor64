$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_eval_20261101'
$sup=Join-Path $base 'UNCLEAN_j4_ce_supervisor_v1.py'
$lock=Join-Path $base 'UNCLEAN_J4_CE1996_LAUNCH_ONCE_V1.lock'
$out=Join-Path $base 'UNCLEAN_J4_CE1996_SUPERVISOR_V1.stdout.log'
$err=Join-Path $base 'UNCLEAN_J4_CE1996_SUPERVISOR_V1.stderr.log'
if((Get-FileHash -LiteralPath $sup -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'dafff8b6a85fdae8062a6e15c66a321bea378bb1252ddddf36b5cfe6a0348500'){throw 'supervisor hash mismatch'}
if(Test-Path -LiteralPath 'E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1996_V1'){throw 'supervisor output exists'}
$handle=[System.IO.File]::Open($lock,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::Read)
try {
 $stamp=[Text.Encoding]::UTF8.GetBytes([datetime]::UtcNow.ToString('o'))
 $handle.Write($stamp,0,$stamp.Length);$handle.Flush($true)
} finally {$handle.Dispose()}
$proc=Start-Process -FilePath 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -ArgumentList @('-u',$sup) -WorkingDirectory $base -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
[ordered]@{pid=$proc.Id;launch_utc=[datetime]::UtcNow.ToString('o');supervisor_sha256='dafff8b6a85fdae8062a6e15c66a321bea378bb1252ddddf36b5cfe6a0348500';lock=$lock;note='process started; admission and child launch not yet established'} | ConvertTo-Json -Compress
