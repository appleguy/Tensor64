$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'
$script='N:\Paperclip\workspaces\tensor64\sco339\j4_two_seed_gate_v1.py'
$out=Join-Path $root 'TWO_SEED_GATE.json'
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' $script $root $out
if($LASTEXITCODE -ne 0){throw 'gate aggregation failed'}
[ordered]@{script_sha256=(Get-FileHash $script -Algorithm SHA256).Hash.ToLowerInvariant();receipt_sha256=(Get-FileHash $out -Algorithm SHA256).Hash.ToLowerInvariant()}|ConvertTo-Json -Compress
