# GPU1_QUEUE_NEED_BYTES=0
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$code='C:\Tensor64\e3v2-run-code'
$repo='E:\z-src\tensor64-g2b-canary'
$env:PYTHONPATH="$code;$repo"
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$receipt='E:\Tensor64\gpu1-queue\done\341-e3v2-train-c16.exitcode'
if(!(Test-Path -LiteralPath $receipt) -or (Get-Content -LiteralPath $receipt -Raw).Trim() -ne '0') { throw 'training receipt missing or failed' }
$scorer=Join-Path $code 'experiments\teacher_transfer_v1\tokenizer_choice_v1\e3_mellum\eval_stream.py'
$answer='E:\Tensor64\e3-mellum-v1\answer-bpb-code\answer_bpb.py'
if((Get-FileHash -LiteralPath $scorer -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'ae2057d90d0c8d1416d1b90ac8057d698c681ca42729052d80825edcfe545d3c') { throw 'validation scorer hash mismatch' }
if((Get-FileHash -LiteralPath $answer -Algorithm SHA256).Hash.ToLowerInvariant() -ne '16fb8b123c870c579b63289febb61b69e2fd48a0a569932e95fb3a5b34b3492b') { throw 'answer scorer hash mismatch' }
if((Get-PSDrive E).Free -lt 20GB) { throw 'E: reserve unavailable' }
$dir='C:\Tensor64\e3v2-relaunch-1996-c16'
$checkpoint=Join-Path $dir 'final.pt'
$tok='E:\Tensor64\e3-mellum-v1\inputs\c16\tokenizer.json'
Set-Location $repo
& $py $scorer --panel 'C:\Tensor64\e3v2-cpu-smoke\panel.jsonl' --panel-sha256 '2acb441d3d4d70a17d1e12658a47d3f7c1e6f0d6fcea501a96d0225dc684c856' --checkpoint $checkpoint --tokenizer $tok --out (Join-Path $dir 'val-nll-per-byte.json')
if($LASTEXITCODE -ne 0) { throw "validation failed: $LASTEXITCODE" }
& $py $answer score --panel 'E:\Tensor64\e3-mellum-v1\answer-bpb-panel.jsonl' --panel-sha256 '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1' --checkpoint $checkpoint --tokenizer $tok --out (Join-Path $dir 'answer-bpb.json') --profile (Join-Path $dir 'answer-bpb-profile.json')
if($LASTEXITCODE -ne 0) { throw "answer scoring failed: $LASTEXITCODE" }
exit 0
