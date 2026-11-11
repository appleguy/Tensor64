# GPU1_QUEUE_NEED_BYTES=16777216
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$root='E:\Tensor64\e3-mellum-v1'
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
# The other GPU queue may finish later; all scoring jobs on this queue precede this one.
foreach ($id in 210..223) {
  $pattern="{0}-e3-answer-bpb-*.exitcode" -f $id
  $done=$null
  for ($attempt=0; $attempt -lt 5760; $attempt++) {
    $failed=@(Get-ChildItem 'E:\Tensor64\gpu0-queue\failed','E:\Tensor64\gpu1-queue\failed' -Filter $pattern)
    if ($failed.Count) { throw "Scoring job $id failed" }
    $done=@(Get-ChildItem 'E:\Tensor64\gpu0-queue\done','E:\Tensor64\gpu1-queue\done' -Filter $pattern)
    if ($done.Count -gt 0) { break }
    Start-Sleep -Seconds 30
  }
  if ($done.Count -ne 1 -or (Get-Content -LiteralPath $done[0].FullName -Raw).Trim() -ne '0') { throw "Scoring receipt unavailable: $id" }
}
& $py (Join-Path $root 'answer-bpb-extended-code\compare_e3_extended.py') --root $root --out (Join-Path $root 'answer-bpb-extended\comparison.json')
if ($LASTEXITCODE -ne 0) { throw 'Extended comparison failed' }
exit 0
