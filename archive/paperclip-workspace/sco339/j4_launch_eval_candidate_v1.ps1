$ErrorActionPreference='Stop'
$source='N:\Paperclip\workspaces\tensor64\sco339\UNCLEAN_j4_eval_supervisor_candidate_v1.py'
$base='E:\Tensor64\sco339_eval_20261101'
$sup=Join-Path $base 'UNCLEAN_j4_eval_supervisor_candidate_v1.py'
$expected='4fef303a5447dfab17e2191bac797837682fe4e5c105785323bc5e357f32d806'
if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw 'source hash mismatch'}
if(Test-Path -LiteralPath $sup){throw 'staged supervisor already exists'}
if(Test-Path -LiteralPath 'E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'){throw 'evaluation root exists'}
Copy-Item -LiteralPath $source -Destination $sup
if ((Get-FileHash -LiteralPath $sup -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw 'staged hash mismatch'}
$lock=Join-Path $base 'UNCLEAN_J4_EVAL_LAUNCH_ONCE_V1.lock'
$handle=[IO.File]::Open($lock,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
try{$stamp=[Text.Encoding]::UTF8.GetBytes([datetime]::UtcNow.ToString('o'));$handle.Write($stamp,0,$stamp.Length);$handle.Flush($true)}finally{$handle.Dispose()}
$out=Join-Path $base 'UNCLEAN_J4_EVAL_SUPERVISOR_V1.stdout.log'
$err=Join-Path $base 'UNCLEAN_J4_EVAL_SUPERVISOR_V1.stderr.log'
$proc=Start-Process -FilePath 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -ArgumentList @('-u',$sup) -WorkingDirectory $base -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
[ordered]@{pid=$proc.Id;launch_utc=[datetime]::UtcNow.ToString('o');supervisor_sha256=$expected;note='Supervisor started; fresh admission and child not yet established.'} | ConvertTo-Json -Compress
