# GPU1_QUEUE_NEED_BYTES=1073741824
$ErrorActionPreference='Stop'
$env:PYTHONDONTWRITEBYTECODE='1'
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$root='C:\Tensor64\e3-mellum-v1'
$code=Join-Path $root 'compare-long.py'
$expected='70f677fc2287078b5867acce11b4ae7010fc82e4ceb8c3b50c6a3c979b302581'
if ((Get-FileHash -LiteralPath $code -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Comparison code hash mismatch' }
$required=@(@('gpu0-queue','250-e3-long1996-p16-bpb'),@('gpu1-queue','251-e3-long1996-c16-bpb'),@('gpu0-queue','270-e3-long1997-p16-bpb'),@('gpu1-queue','271-e3-long1997-c16-bpb'),@('gpu0-queue','272-e3-long1998-p16-bpb'),@('gpu1-queue','273-e3-long1998-c16-bpb'),@('gpu0-queue','274-e3-longce1996-p16-bpb'),@('gpu1-queue','275-e3-longce1996-c16-bpb'))
foreach ($entry in $required) {
  $queue=$entry[0]; $name=$entry[1]; $done="E:\Tensor64\$queue\done\$name.exitcode"; $failed="E:\Tensor64\$queue\failed\$name.exitcode"
  for ($i=0; $i -lt 1440 -and !(Test-Path -LiteralPath $done); $i++) { if (Test-Path -LiteralPath $failed) { throw "Scoring failed: $name" }; Start-Sleep -Seconds 30 }
  if (!(Test-Path -LiteralPath $done) -or (Get-Content -LiteralPath $done -Raw).Trim() -ne '0') { throw "Scoring incomplete or failed: $name" }
}
& $py $code --root $root --out (Join-Path $root 'long-answer-bpb-comparison.json')
if ($LASTEXITCODE -ne 0) { throw "Comparison failed: $LASTEXITCODE" }
exit 0
