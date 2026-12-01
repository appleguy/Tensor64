$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH='E:\Tensor64\sco165\source_v2'
$env:OMP_NUM_THREADS='2'
$root='E:\Tensor64\sco339_eval_20261101'
$script=Join-Path $root 'UNCLEAN_test_kd_position_chunked_head_v1.py'
$out=Join-Path $root 'UNCLEAN_J4_CHUNKED_CPU_TEST_V1.stdout.json'
$err=Join-Path $root 'UNCLEAN_J4_CHUNKED_CPU_TEST_V1.stderr.log'
if((Test-Path $out) -or (Test-Path $err)){throw 'existing test output; do not repeat'}
$proc=Start-Process -FilePath 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' -ArgumentList @('-u',$script) -WorkingDirectory $root -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -Wait
$hash=if(Test-Path $out){(Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant()}else{$null}
$stderr=if(Test-Path $err){Get-Content -LiteralPath $err -Tail 3}else{@()}
[ordered]@{exit_code=$proc.ExitCode;stdout=$out;sha256=$hash;stderr=$stderr;scope='synthetic CPU model only; CUDA memory and numeric equivalence not proven'} | ConvertTo-Json -Depth 4 -Compress
if($proc.ExitCode -ne 0){exit $proc.ExitCode}
