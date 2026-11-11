# GPU1_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$root='E:\Tensor64\e3-mellum-v1'
$env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$code=Join-Path $root 'answer-bpb-code\answer_bpb.py'
$panel=Join-Path $root 'answer-bpb-panel.jsonl'
$panelSha='5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'
Set-Location $env:PYTHONPATH
foreach ($arm in 'p16','c16') {
  $job=if ($arm -eq 'p16') {'132-e3-1997-p16'} else {'133-e3-1997-c16'}
  $receipt="E:\Tensor64\gpu1-queue\done\$job.exitcode"
  if (!(Test-Path $receipt) -or (Get-Content $receipt -Raw).Trim() -ne '0') { throw "Training receipt missing or failed: $job" }
  $dir=Join-Path $root "train-1997-$arm"
  & $py $code score --panel $panel --panel-sha256 $panelSha --checkpoint (Join-Path $dir 'final.pt') --tokenizer (Join-Path $root "inputs\$arm\tokenizer.json") --out (Join-Path $dir 'answer-bpb.json') --profile (Join-Path $dir 'answer-bpb-profile.json')
  if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $arm" }
}
$receipt='E:\Tensor64\gpu0-queue\done\170-e3-answer-bpb-1996.exitcode'
for ($i=0; $i -lt 720 -and !(Test-Path $receipt); $i++) {
  if (Test-Path 'E:\Tensor64\gpu0-queue\failed\170-e3-answer-bpb-1996.exitcode') { throw '1996 scoring failed' }
  Start-Sleep -Seconds 30
}
if (!(Test-Path $receipt) -or (Get-Content $receipt -Raw).Trim() -ne '0') { throw '1996 scoring incomplete or failed' }
& $py $code compare --p16-1996 (Join-Path $root 'train-1996-p16\answer-bpb.json') --p16-1997 (Join-Path $root 'train-1997-p16\answer-bpb.json') --c16-1996 (Join-Path $root 'train-1996-c16\answer-bpb.json') --c16-1997 (Join-Path $root 'train-1997-c16\answer-bpb.json') --out (Join-Path $root 'answer-bpb-comparison.json')
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
exit 0
