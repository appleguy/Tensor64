# GPU0_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
$env:PYTHONDONTWRITEBYTECODE='1'
$root='E:\Tensor64\e3-mellum-v1'
$env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$code=Join-Path $root 'answer-bpb-code\answer_bpb.py'
$panel=Join-Path $root 'answer-bpb-panel.jsonl'
$panelSha='5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
$receipt='E:\Tensor64\gpu0-queue\done\264-e3-longce1996-p16.exitcode'
if (!(Test-Path -LiteralPath $receipt) -or (Get-Content -LiteralPath $receipt -Raw).Trim() -ne '0') { throw 'Training receipt missing or failed' }
$dir='C:\Tensor64\e3-mellum-v1\train-ce-only-seed1996-long2000-p16'
Set-Location $env:PYTHONPATH
& $py $code score --panel $panel --panel-sha256 $panelSha --checkpoint (Join-Path $dir 'final.pt') --tokenizer (Join-Path $root 'inputs\p16\tokenizer.json') --out (Join-Path $dir 'answer-bpb.json') --profile (Join-Path $dir 'answer-bpb-profile.json')
if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $LASTEXITCODE" }
exit 0
