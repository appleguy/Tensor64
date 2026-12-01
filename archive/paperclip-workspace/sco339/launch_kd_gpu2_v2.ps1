$ErrorActionPreference='Stop'
$base='E:\Tensor64\sco339_eval_20261101'
$src='N:\Paperclip\workspaces\tensor64\sco339\kd_gpu2_supervisor_v2.py'
$dst=Join-Path $base 'kd_gpu2_supervisor_v2.py'
$out=Join-Path $base 'kd_gpu2_supervisor_v2.stdout'
$err=Join-Path $base 'kd_gpu2_supervisor_v2.stderr'
$hash='376428fd95e83b9edd913ad342ee4cd387ffb9af966b5bb9436fbb799ce4125f'
if((Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash){throw 'source hash mismatch'}
if((Test-Path $dst) -or (Test-Path $out) -or (Test-Path $err)){throw 'launch files already exist'}
Copy-Item -LiteralPath $src -Destination $dst
if((Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash){throw 'staged hash mismatch'}
$proc=Start-Process -FilePath 'C:\Users\Tech\AppData\Local\Programs\Python\Python312\python.exe' -ArgumentList @('-u',$dst) -WorkingDirectory $base -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
[ordered]@{pid=$proc.Id;utc=[DateTime]::UtcNow.ToString('o');sourceSha256=$hash;stdout=$out;stderr=$err} | ConvertTo-Json -Compress
